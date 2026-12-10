// -*- mode: java; c-basic-offset: 2; -*-
// Copyright 2026 MIT, All rights reserved
// Released under the Apache License, Version 2.0
// http://www.apache.org/licenses/LICENSE-2.0

package com.google.appinventor.components.runtime.chatbot;

import android.os.Build;
import android.util.Log;

import java.lang.reflect.Array;
import java.lang.reflect.Constructor;
import java.lang.reflect.InvocationHandler;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.lang.reflect.Proxy;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Runs LiteRT-LM models (for example Gemma) on the device for ChatBot's "local" provider.
 *
 * <p>The calls mirror the Google AI Edge Gallery's LlmChatModelHelper: an {@code Engine} is built
 * from an {@code EngineConfig} and initialized, a {@code Conversation} is created from it with the
 * system prompt, and each question is answered with {@code Conversation.sendMessageAsync}, whose
 * {@code MessageCallback} receives the reply piece by piece as it is generated. A question with
 * an image is sent as {@code Contents.of(Content.ImageBytes(png), Content.Text(question))}, the
 * image first, as in the Gallery's "Ask Image" task.
 * LiteRT-LM is distributed as Java 21 bytecode, which the JDK used to build App Inventor cannot
 * compile against, so these classes are reached through reflection. The AAR itself is packaged
 * into apps by the build server like any other component library.
 *
 * <p>An engine holds the model weights, takes seconds to load and uses gigabytes of memory, so a
 * single engine is shared by every ChatBot in the app and stays loaded between conversations.
 * Each ChatBot owns its own conversation. All work is serialized on one lock: CPU inference
 * already uses every core, and it guarantees a conversation is never used while the engine it
 * belongs to is being replaced.
 *
 * <p>The language model always runs on the CPU. The vision encoder is only loaded once an image
 * is used, since text-only apps do not need it. Like the Gallery, it runs on the GPU; if that
 * fails (for example on a device or emulator without OpenCL), it runs on the CPU instead.
 */
public final class LiteRtLmBridge {
  private static final String LOG_TAG = "LiteRtLmBridge";
  private static final String PACKAGE = "com.google.ai.edge.litertlm.";
  private static final String GPU = "GPU";
  private static final String CPU = "CPU";

  private static final Object LOCK = new Object();
  private static final Set<LiteRtLmBridge> OPEN = new HashSet<>();   // guarded by LOCK
  private static Object engine;                                       // guarded by LOCK
  private static volatile String enginePath;                          // written under LOCK
  // The backend of the engine's vision encoder, or null if it was loaded without one.
  private static volatile String engineVisionBackend;                 // written under LOCK
  // Set once the GPU vision encoder has failed, so the CPU one is used from then on.
  private static boolean gpuVisionFailed = false;                     // guarded by LOCK

  private Object conversation;                                        // guarded by LOCK
  private volatile boolean resetRequested = false;

  /** Receives a reply while it is being generated. Called on a LiteRT-LM worker thread. */
  public interface ResponseListener {
    /**
     * @param chunk the text generated since the previous call
     * @param responseSoFar the reply generated so far, including {@code chunk}
     */
    void onPartialResponse(String chunk, String responseSoFar);
  }

  /**
   * Whether this device can run LiteRT-LM. Its native library is only built for 64-bit ARM and
   * x86 devices, and it targets Android 7.0 (API 24) and later.
   */
  public static boolean isDeviceSupported() {
    if (Build.VERSION.SDK_INT < 24) {
      return false;
    }
    List<String> abis = Arrays.asList(Build.SUPPORTED_ABIS);
    return abis.contains("arm64-v8a") || abis.contains("x86_64");
  }

  /**
   * Whether the given model is loaded, so that a conversation with it can start right away.
   * Does not block.
   *
   * @param modelPath the {@code .litertlm} file
   * @param vision whether the model must also be able to see images
   */
  public static boolean isLoaded(String modelPath, boolean vision) {
    return modelPath.equals(enginePath) && (!vision || engineVisionBackend != null);
  }

  /**
   * Loads a model, unless it is loaded already. This takes seconds to tens of seconds, and
   * replaces any other model that is loaded. Must not be called on the UI thread.
   *
   * @param modelPath the {@code .litertlm} file to run
   * @param maxNumTokens the maximum number of tokens (prompt plus reply) for the engine
   * @param vision whether to also load the model's vision encoder, so it can see images
   */
  public static void loadModel(String modelPath, int maxNumTokens, boolean vision)
      throws Exception {
    synchronized (LOCK) {
      ensureEngine(modelPath, maxNumTokens, vision);
    }
  }

  /**
   * Sends a question, and optionally an image, to the model and waits for its reply, which is
   * also passed to {@code listener} piece by piece as it is generated (like the Gallery's chat
   * screen). Loads the model first if needed. Must not be called on the UI thread.
   *
   * @param modelPath the {@code .litertlm} file to run
   * @param maxNumTokens the maximum number of tokens (prompt plus reply) for the engine
   * @param system the system prompt used if a new conversation is started
   * @param question the user's message
   * @param image a PNG or JPEG image the question is about, or null for a text-only question
   * @param listener receives the reply as it is generated, may be null
   * @return the model's complete reply
   */
  public String converse(String modelPath, int maxNumTokens, String system, String question,
      byte[] image, ResponseListener listener) throws Exception {
    synchronized (LOCK) {
      boolean vision = image != null;
      AtomicBoolean replyStarted = new AtomicBoolean(false);
      try {
        return converseOnce(modelPath, maxNumTokens, system, question, image, listener,
            replyStarted);
      } catch (Exception | LinkageError e) {
        // The GPU vision encoder may load lazily and only fail on the first image. If so, and
        // nothing was shown to the user yet, reload the model with the CPU encoder and try again.
        if (!vision || !GPU.equals(engineVisionBackend) || replyStarted.get()) {
          throw e;
        }
        Log.w(LOG_TAG, "GPU vision failed, retrying on the CPU", e);
        gpuVisionFailed = true;
        closeEngine();
        return converseOnce(modelPath, maxNumTokens, system, question, image, listener,
            replyStarted);
      }
    }
  }

  /**
   * Forgets the current conversation; the next call to {@link #converse} starts a new one. Does
   * not block, so it is safe to call on the UI thread while a reply is being generated.
   */
  public void reset() {
    resetRequested = true;
  }

  /**
   * Releases this instance's conversation. The shared engine stays loaded for reuse. Blocks
   * while a reply is being generated, so call it off the UI thread.
   */
  public void close() {
    synchronized (LOCK) {
      closeConversation();
    }
  }

  // Must hold LOCK.
  private String converseOnce(String modelPath, int maxNumTokens, String system,
      String question, byte[] image, final ResponseListener listener,
      final AtomicBoolean replyStarted) throws Exception {
    ensureEngine(modelPath, maxNumTokens, image != null);
    if (resetRequested || conversation == null) {
      resetRequested = false;
      closeConversation();
      conversation = createConversation(system);
      OPEN.add(this);
    }

    final StringBuilder reply = new StringBuilder();
    final AtomicReference<Throwable> failure = new AtomicReference<>();
    final CountDownLatch finished = new CountDownLatch(1);
    Class<?> callbackClass = load("MessageCallback");
    // MessageCallback is a LiteRT-LM interface, so implement it with a dynamic proxy.
    Object callback = Proxy.newProxyInstance(callbackClass.getClassLoader(),
        new Class<?>[] {callbackClass}, new InvocationHandler() {
          @Override
          public Object invoke(Object proxy, Method method, Object[] args) {
            switch (method.getName()) {
              case "onMessage":   // onMessage(Message): the next piece of the reply.
                onChunk(String.valueOf(args[0]));
                return null;
              case "onDone":
                finished.countDown();
                return null;
              case "onError":     // onError(Throwable)
                failure.set((Throwable) args[0]);
                finished.countDown();
                return null;
              case "equals":
                return proxy == args[0];
              case "hashCode":
                return System.identityHashCode(proxy);
              case "toString":
                return "LiteRtLmBridge.MessageCallback";
              default:
                return null;
            }
          }

          private void onChunk(String chunk) {   // Message.toString() joins its text.
            if (chunk.isEmpty()) {
              return;
            }
            replyStarted.set(true);
            String soFar;
            synchronized (reply) {
              reply.append(chunk);
              soFar = reply.toString();
            }
            if (listener != null) {
              try {
                listener.onPartialResponse(chunk, soFar);
              } catch (RuntimeException e) {
                Log.w(LOG_TAG, "Response listener failed", e);
              }
            }
          }
        });

    long start = System.currentTimeMillis();
    if (image == null) {
      invoke(conversation, "sendMessageAsync", new Class<?>[] {String.class, callbackClass},
          question, callback);
    } else {
      Object contents = imageAndText(image, question);
      invoke(conversation, "sendMessageAsync",
          new Class<?>[] {load("Contents"), callbackClass}, contents, callback);
    }
    finished.await();
    Log.d(LOG_TAG, "Reply generated in " + (System.currentTimeMillis() - start) + " ms"
        + (image != null ? " (with image, vision on " + engineVisionBackend + ")" : ""));

    Throwable error = failure.get();
    if (error instanceof Error) {
      throw (Error) error;
    } else if (error instanceof Exception) {
      throw (Exception) error;
    } else if (error != null) {
      throw new Exception(error);
    }
    synchronized (reply) {
      return reply.toString();
    }
  }

  /** Builds {@code Contents.of(Content.ImageBytes(image), Content.Text(question))}. */
  private static Object imageAndText(byte[] image, String question) throws Exception {
    Class<?> contentClass = load("Content");
    Class<?> contentsClass = load("Contents");
    List<Object> parts = new ArrayList<>();
    parts.add(construct(load("Content$ImageBytes"), new Class<?>[] {byte[].class}, image));
    if (question != null && !question.trim().isEmpty()) {
      // Text after the image, as the Gallery does, so the model reads the question after it.
      parts.add(construct(load("Content$Text"), new Class<?>[] {String.class}, question));
    }
    Object array = Array.newInstance(contentClass, parts.size());
    for (int i = 0; i < parts.size(); i++) {
      Array.set(array, i, parts.get(i));
    }
    Object companion = contentsClass.getField("Companion").get(null);   // Contents.of(Content...)
    return invoke(companion, "of", new Class<?>[] {array.getClass()}, array);
  }

  private void closeConversation() {
    if (conversation != null) {
      closeQuietly(conversation);
      conversation = null;
    }
    OPEN.remove(this);
  }

  // Must hold LOCK.
  private static void ensureEngine(String modelPath, int maxNumTokens, boolean vision)
      throws Exception {
    if (engine != null && isLoaded(modelPath, vision)) {
      return;
    }
    closeEngine();
    if (!vision) {
      engine = createEngine(modelPath, maxNumTokens, null);
    } else if (!gpuVisionFailed) {
      try {
        engine = createEngine(modelPath, maxNumTokens, GPU);
      } catch (Exception | LinkageError e) {
        Log.w(LOG_TAG, "Unable to run vision on the GPU, using the CPU", e);
        gpuVisionFailed = true;
        engine = createEngine(modelPath, maxNumTokens, CPU);
      }
    } else {
      engine = createEngine(modelPath, maxNumTokens, CPU);
    }
    enginePath = modelPath;
  }

  // Must hold LOCK. Conversations belong to the engine and must be closed before it is.
  private static void closeEngine() {
    for (LiteRtLmBridge bridge : new ArrayList<>(OPEN)) {
      bridge.closeConversation();
    }
    if (engine != null) {
      closeQuietly(engine);
    }
    engine = null;
    enginePath = null;
    engineVisionBackend = null;
  }

  /**
   * Creates and initializes an engine.
   *
   * @param visionBackend GPU or CPU to load the vision encoder on that backend, or null to load
   *     the model without it (text only)
   */
  private static Object createEngine(String modelPath, int maxNumTokens, String visionBackend)
      throws Exception {
    long start = System.currentTimeMillis();
    Class<?> backendClass = load("Backend");
    Class<?> engineConfigClass = load("EngineConfig");
    // The language model runs on the CPU. The GPU would be faster, but it does not work on every
    // device, and a failure there would break text chat too.
    Object cpu = construct(load("Backend$CPU"), new Class<?>[0]);
    Object vision = visionBackend == null ? null
        : construct(load("Backend$" + visionBackend), new Class<?>[0]);
    // EngineConfig(modelPath, backend, visionBackend, audioBackend, maxNumTokens). Audio stays
    // disabled.
    Object config = construct(engineConfigClass,
        new Class<?>[] {String.class, backendClass, backendClass, backendClass, Integer.class},
        modelPath, cpu, vision, null, maxNumTokens);
    Object newEngine = construct(load("Engine"), new Class<?>[] {engineConfigClass}, config);
    try {
      invoke(newEngine, "initialize", new Class<?>[0]);
    } catch (Exception | Error e) {
      closeQuietly(newEngine);
      throw e;
    }
    engineVisionBackend = visionBackend;
    Log.d(LOG_TAG, "Loaded " + modelPath
        + (visionBackend != null ? " with vision on the " + visionBackend : "")
        + " in " + (System.currentTimeMillis() - start) + " ms");
    return newEngine;
  }

  private static Object createConversation(String system) throws Exception {
    Class<?> contentsClass = load("Contents");
    Class<?> conversationConfigClass = load("ConversationConfig");
    Object systemInstruction = null;
    if (system != null && !system.isEmpty()) {
      Object companion = contentsClass.getField("Companion").get(null);   // Contents.of(String)
      systemInstruction = invoke(companion, "of", new Class<?>[] {String.class}, system);
    }
    Object config = construct(conversationConfigClass, new Class<?>[] {contentsClass},
        systemInstruction);
    return invoke(engine, "createConversation", new Class<?>[] {conversationConfigClass}, config);
  }

  private static Class<?> load(String name) {
    try {
      return Class.forName(PACKAGE + name);
    } catch (ClassNotFoundException e) {
      throw new IllegalStateException("This app (or Companion) was built without on-device "
          + "model support. Rebuild it with a version of App Inventor that includes LiteRT-LM.", e);
    }
  }

  private static Object construct(Class<?> type, Class<?>[] parameterTypes, Object... args)
      throws Exception {
    Constructor<?> constructor = type.getConstructor(parameterTypes);
    try {
      return constructor.newInstance(args);
    } catch (InvocationTargetException e) {
      throw unwrap(e);
    }
  }

  private static Object invoke(Object target, String name, Class<?>[] parameterTypes,
      Object... args) throws Exception {
    try {
      return target.getClass().getMethod(name, parameterTypes).invoke(target, args);
    } catch (InvocationTargetException e) {
      throw unwrap(e);
    }
  }

  private static Exception unwrap(InvocationTargetException e) {
    Throwable cause = e.getCause();
    if (cause instanceof Error) {
      throw (Error) cause;
    }
    return cause instanceof Exception ? (Exception) cause : e;
  }

  private static void closeQuietly(Object closeable) {
    try {
      invoke(closeable, "close", new Class<?>[0]);
    } catch (Exception e) {
      Log.w(LOG_TAG, "Unable to close " + closeable.getClass().getSimpleName(), e);
    }
  }
}
