// -*- mode: java; c-basic-offset: 2; -*-
// Copyright 2026 MIT, All rights reserved
// Released under the Apache License, Version 2.0
// http://www.apache.org/licenses/LICENSE-2.0

package com.google.appinventor.components.runtime.chatbot;

import android.os.Build;
import android.util.Log;

import java.lang.reflect.Constructor;
import java.lang.reflect.InvocationTargetException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Runs LiteRT-LM models (for example Gemma) on the device for ChatBot's "local" provider.
 *
 * <p>The calls mirror the Google AI Edge Gallery's LlmChatModelHelper: an {@code Engine} is built
 * from an {@code EngineConfig} and initialized, a {@code Conversation} is created from it with the
 * system prompt, and each question is answered with {@code Conversation.sendMessage(String)}.
 * LiteRT-LM is distributed as Java 21 bytecode, which the JDK used to build App Inventor cannot
 * compile against, so these classes are reached through reflection. The AAR itself is packaged
 * into apps by the build server like any other component library.
 *
 * <p>An engine holds the model weights, takes seconds to load and uses gigabytes of memory, so a
 * single engine is shared by every ChatBot in the app and stays loaded between conversations.
 * Each ChatBot owns its own conversation. All work is serialized on one lock: CPU inference
 * already uses every core, and it guarantees a conversation is never used while the engine it
 * belongs to is being replaced.
 */
public final class LiteRtLmBridge {
  private static final String LOG_TAG = "LiteRtLmBridge";
  private static final String PACKAGE = "com.google.ai.edge.litertlm.";

  private static final Object LOCK = new Object();
  private static final Set<LiteRtLmBridge> OPEN = new HashSet<>();   // guarded by LOCK
  private static Object engine;                                       // guarded by LOCK
  private static String enginePath;                                   // guarded by LOCK

  private Object conversation;                                        // guarded by LOCK
  private volatile boolean resetRequested = false;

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
   * Sends a question to the model and waits for its reply. The first call loads the model,
   * which can take a while. Must not be called on the UI thread.
   *
   * @param modelPath the {@code .litertlm} file to run
   * @param maxNumTokens the maximum number of tokens (prompt plus reply) for the engine
   * @param system the system prompt used if a new conversation is started
   * @param question the user's message
   * @return the model's reply
   */
  public String converse(String modelPath, int maxNumTokens, String system, String question)
      throws Exception {
    synchronized (LOCK) {
      ensureEngine(modelPath, maxNumTokens);
      if (resetRequested || conversation == null) {
        resetRequested = false;
        closeConversation();
        conversation = createConversation(system);
        OPEN.add(this);
      }
      long start = System.currentTimeMillis();
      Object reply = invoke(conversation, "sendMessage", new Class<?>[] {String.class}, question);
      Log.d(LOG_TAG, "Reply generated in " + (System.currentTimeMillis() - start) + " ms");
      return String.valueOf(reply);   // Message.toString() joins the text of the reply.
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

  private void closeConversation() {
    if (conversation != null) {
      closeQuietly(conversation);
      conversation = null;
    }
    OPEN.remove(this);
  }

  private static void ensureEngine(String modelPath, int maxNumTokens) throws Exception {
    if (engine != null && modelPath.equals(enginePath)) {
      return;
    }
    // Switching models: conversations belong to the old engine and must be closed before it is.
    for (LiteRtLmBridge bridge : new ArrayList<>(OPEN)) {
      bridge.closeConversation();
    }
    if (engine != null) {
      closeQuietly(engine);
      engine = null;
      enginePath = null;
    }

    long start = System.currentTimeMillis();
    Class<?> backendClass = load("Backend");
    Class<?> engineConfigClass = load("EngineConfig");
    // The GPU backend needs <uses-native-library android:name="libOpenCL.so"/> in the app's
    // manifest on Android 12+, which components cannot add yet, so run on the CPU.
    Object cpu = construct(load("Backend$CPU"), new Class<?>[0]);
    // EngineConfig(modelPath, backend, visionBackend, audioBackend, maxNumTokens). Vision and
    // audio stay disabled, so only text is supported.
    Object config = construct(engineConfigClass,
        new Class<?>[] {String.class, backendClass, backendClass, backendClass, Integer.class},
        modelPath, cpu, null, null, maxNumTokens);
    Object newEngine = construct(load("Engine"), new Class<?>[] {engineConfigClass}, config);
    try {
      invoke(newEngine, "initialize", new Class<?>[0]);
    } catch (Exception | Error e) {
      closeQuietly(newEngine);
      throw e;
    }
    engine = newEngine;
    enginePath = modelPath;
    Log.d(LOG_TAG, "Loaded " + modelPath + " in " + (System.currentTimeMillis() - start) + " ms");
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
