// -*- mode: swift; swift-mode:basic-offset: 2; -*-
// Copyright 2026 MIT, All rights reserved.
// Released under the Apache License, Version 2.0
// http://www.apache.org/licenses/LICENSE-2.0

import Foundation
import LiteRTLM

/**
 * Runs LiteRT-LM models (for example Gemma) on the device for ChatBot's "local" provider. This is
 * the iOS version of the Android LiteRtLmBridge, using LiteRT-LM's Swift API.
 *
 * An `Engine` is built from an `EngineConfig` and initialized, a `Conversation` is created from
 * it with the system prompt, and each question is answered with
 * `Conversation.sendMessageStream`, which yields the reply piece by piece as it is generated. A
 * question with an image is sent as the image followed by the question, as in the Google AI Edge
 * Gallery's "Ask Image" task.
 *
 * An engine holds the model weights, takes seconds to load and uses gigabytes of memory, so a
 * single engine is shared by every ChatBot in the app and stays loaded between conversations.
 * Each ChatBot owns its own conversation. All work runs one operation at a time: inference
 * already uses the whole GPU or CPU, and it guarantees a conversation is never used while the
 * engine it belongs to is being replaced.
 *
 * Like the Gallery on iOS, the model runs on the GPU (Metal). If that fails, it runs on the CPU
 * instead for the rest of the session. The vision encoder is only loaded once an image is used,
 * since text-only apps do not need it.
 */
final class LiteRtLmBridge {
  typealias ChunkHandler = (_ chunk: String, _ responseSoFar: String) -> Void

  // Shared state. Only used inside `serialized` operations, except for the loaded model's
  // description, which `isLoaded` reads under `stateLock` without waiting.
  private static var engine: Engine?
  private static var engineOnGPU = false
  private static var gpuFailed = false   // Set once the GPU has failed; the CPU is used from then on.
  private static var openBridges = [ObjectIdentifier: LiteRtLmBridge]()
  private static let stateLock = NSLock()
  private static var loadedPath: String?        // guarded by stateLock
  private static var loadedWithVision = false   // guarded by stateLock

  private static let chainLock = NSLock()
  private static var chain: Task<Void, Never>?   // guarded by chainLock

  private var conversation: Conversation?   // Only used inside `serialized` operations.
  private let resetLock = NSLock()
  private var resetRequested = false        // guarded by resetLock

  /**
   * Whether the given model is loaded, so that a conversation with it can start right away.
   * Does not wait.
   *
   * - Parameter modelPath: the `.litertlm` file
   * - Parameter vision: whether the model must also be able to see images
   */
  static func isLoaded(_ modelPath: String, vision: Bool) -> Bool {
    stateLock.lock()
    defer { stateLock.unlock() }
    return loadedPath == modelPath && (!vision || loadedWithVision)
  }

  /**
   * Loads a model, unless it is loaded already. This takes seconds to tens of seconds, and
   * replaces any other model that is loaded.
   *
   * - Parameter modelPath: the `.litertlm` file to run
   * - Parameter maxNumTokens: the maximum number of tokens (prompt plus reply) for the engine
   * - Parameter vision: whether to also load the model's vision encoder, so it can see images
   */
  static func loadModel(_ modelPath: String, maxNumTokens: Int, vision: Bool) async throws {
    try await serialized {
      try await ensureEngine(modelPath, maxNumTokens, vision)
    }
  }

  /**
   * Sends a question, and optionally an image, to the model and waits for its reply, which is
   * also passed to `onChunk` piece by piece as it is generated. Loads the model first if needed.
   *
   * - Parameter modelPath: the `.litertlm` file to run
   * - Parameter maxNumTokens: the maximum number of tokens (prompt plus reply) for the engine
   * - Parameter system: the system prompt used if a new conversation is started
   * - Parameter question: the user's message
   * - Parameter image: a PNG or JPEG image the question is about, or nil for a text-only question
   * - Parameter onChunk: receives the reply as it is generated, on a background thread
   * - Returns: the model's complete reply
   */
  func converse(modelPath: String, maxNumTokens: Int, system: String, question: String,
                image: Data?, onChunk: @escaping ChunkHandler) async throws -> String {
    return try await LiteRtLmBridge.serialized {
      var replyStarted = false
      do {
        return try await self.converseOnce(modelPath, maxNumTokens, system, question, image,
                                           onChunk, &replyStarted)
      } catch {
        // The GPU may only fail once it is used, for example when the vision encoder sees its
        // first image. If so, and nothing was shown to the user yet, reload the model on the CPU
        // and try again.
        if replyStarted || !LiteRtLmBridge.engineOnGPU {
          throw error
        }
        NSLog("LiteRtLmBridge: GPU failed, retrying on the CPU: %@", "\(error)")
        LiteRtLmBridge.gpuFailed = true
        LiteRtLmBridge.closeEngine()
        return try await self.converseOnce(modelPath, maxNumTokens, system, question, image,
                                           onChunk, &replyStarted)
      }
    }
  }

  /**
   * Forgets the current conversation; the next call to `converse` starts a new one. Does not
   * wait, so it is safe to call while a reply is being generated.
   */
  func reset() {
    resetLock.lock()
    resetRequested = true
    resetLock.unlock()
  }

  /// Releases this instance's conversation once any reply being generated is finished. The
  /// shared engine stays loaded for reuse.
  func close() {
    Task {
      try? await LiteRtLmBridge.serialized {
        self.closeConversation()
      }
    }
  }

  // MARK: Private

  /**
   * Runs operations one at a time, in the order they were requested, each one starting after
   * the previous one finished (even if it failed).
   */
  private static func serialized<T: Sendable>(
      _ operation: @escaping () async throws -> T) async throws -> T {
    return try await enqueue(operation).value
  }

  private static func enqueue<T: Sendable>(
      _ operation: @escaping () async throws -> T) -> Task<T, Error> {
    chainLock.lock()
    defer { chainLock.unlock() }
    let previous = chain
    let task = Task<T, Error> {
      _ = await previous?.value
      return try await operation()
    }
    chain = Task {
      _ = try? await task.value
    }
    return task
  }

  private func takeResetRequest() -> Bool {
    resetLock.lock()
    defer { resetLock.unlock() }
    let requested = resetRequested
    resetRequested = false
    return requested
  }

  private func converseOnce(_ modelPath: String, _ maxNumTokens: Int, _ system: String,
                            _ question: String, _ image: Data?, _ onChunk: ChunkHandler,
                            _ replyStarted: inout Bool) async throws -> String {
    try await LiteRtLmBridge.ensureEngine(modelPath, maxNumTokens, image != nil)
    if takeResetRequest() || conversation == nil {
      closeConversation()
      conversation = try await LiteRtLmBridge.createConversation(system)
      LiteRtLmBridge.openBridges[ObjectIdentifier(self)] = self
    }
    guard let conversation = conversation else {
      throw LocalModelError("Unable to start a conversation with the model.")
    }

    let message: LiteRTLM.Message
    if let image = image {
      let question = question.trimmingCharacters(in: .whitespacesAndNewlines)
      // Text after the image, as the Gallery does, so the model reads the question after it.
      message = question.isEmpty
          ? LiteRTLM.Message(of: .imageData(image))
          : LiteRTLM.Message(of: .imageData(image), .text(question))
    } else {
      message = LiteRTLM.Message(question)
    }

    let start = Date()
    var reply = ""
    for try await chunk in conversation.sendMessageStream(message) {
      let text = chunk.toString
      if text.isEmpty {
        continue
      }
      replyStarted = true
      reply += text
      onChunk(text, reply)
    }
    NSLog("LiteRtLmBridge: reply generated in %.0f ms%@", Date().timeIntervalSince(start) * 1000,
          image != nil ? " (with image)" : "")
    return reply
  }

  private func closeConversation() {
    conversation = nil
    LiteRtLmBridge.openBridges[ObjectIdentifier(self)] = nil
  }

  private static func ensureEngine(_ modelPath: String, _ maxNumTokens: Int,
                                   _ vision: Bool) async throws {
    if engine != nil && isLoaded(modelPath, vision: vision) {
      return
    }
    closeEngine()
    if !gpuFailed {
      do {
        engine = try await createEngine(modelPath, maxNumTokens, vision, gpu: true)
        engineOnGPU = true
      } catch {
        NSLog("LiteRtLmBridge: unable to run the model on the GPU, using the CPU: %@", "\(error)")
        gpuFailed = true
      }
    }
    if engine == nil {
      engine = try await createEngine(modelPath, maxNumTokens, vision, gpu: false)
      engineOnGPU = false
    }
    setLoaded(modelPath, vision: vision)
  }

  private static func setLoaded(_ modelPath: String?, vision: Bool) {
    stateLock.lock()
    loadedPath = modelPath
    loadedWithVision = vision
    stateLock.unlock()
  }

  /// Releases the engine. Conversations hold on to the engine they belong to, so they are
  /// released first.
  private static func closeEngine() {
    for bridge in Array(openBridges.values) {
      bridge.closeConversation()
    }
    engine = nil
    engineOnGPU = false
    setLoaded(nil, vision: false)
  }

  /**
   * Creates and initializes an engine.
   *
   * - Parameter vision: whether to load the vision encoder too, on the same backend
   * - Parameter gpu: whether to run on the GPU (Metal) instead of the CPU
   */
  private static func createEngine(_ modelPath: String, _ maxNumTokens: Int, _ vision: Bool,
                                   gpu: Bool) async throws -> Engine {
    let start = Date()
    let backend: Backend = gpu ? .gpu : .cpu()
    let config = try EngineConfig(modelPath: modelPath, backend: backend,
                                  visionBackend: vision ? backend : nil,
                                  maxNumTokens: maxNumTokens)
    let newEngine = Engine(engineConfig: config)
    try await newEngine.initialize()
    NSLog("LiteRtLmBridge: loaded %@%@ on the %@ in %.0f ms", modelPath,
          vision ? " with vision" : "", gpu ? "GPU" : "CPU",
          Date().timeIntervalSince(start) * 1000)
    return newEngine
  }

  private static func createConversation(_ system: String) async throws -> Conversation {
    guard let engine = engine else {
      throw LocalModelError("The model is not loaded.")
    }
    let systemMessage = system.isEmpty ? nil : LiteRTLM.Message(system, role: .system)
    return try await engine.createConversation(with: ConversationConfig(systemMessage: systemMessage))
  }
}
