// -*- mode: swift; swift-mode:basic-offset: 2; -*-
// Copyright 2026 MIT, All rights reserved.
// Released under the Apache License, Version 2.0
// http://www.apache.org/licenses/LICENSE-2.0

import Foundation
import CryptoKit
import UIKit

/// An error from the "local" provider, with a message meant for the App Inventor user.
struct LocalModelError: LocalizedError {
  let message: String

  init(_ message: String) {
    self.message = message
  }

  var errorDescription: String? {
    return message
  }
}

/**
 * Downloads on-device language models (LiteRT-LM `.litertlm` files) the first time they are
 * needed and keeps them on disk, so later conversations, components and (in the Companion)
 * projects reuse the same copy.
 *
 * This is the iOS version of the Android LocalModelCache. Each model lives in a directory named
 * after a hash of its download URL, inside Application Support (which iOS does not purge, unlike
 * Caches) and excluded from iCloud backups. A download is written to a `.part` file that is
 * renamed into place once complete, and an interrupted download is resumed with an HTTP Range
 * request instead of restarted.
 */
final class LocalModelCache {
  /// The model used when the ChatBot's Model property is empty.
  static let defaultModel = "gemma-4-E2B-it"

  /// Context window used for models given by URL, matching the Gallery's Gemma 4 default.
  private static let defaultMaxNumTokens = 4000
  private static let cacheDirName = "litertlm-models"

  /// A model that can be downloaded and run with LiteRT-LM.
  struct ModelSpec {
    let url: URL
    let fileName: String
    /// The size of the file, or -1 if unknown.
    let sizeInBytes: Int64
    /// The maximum number of tokens (prompt plus reply) the engine is configured for.
    let maxNumTokens: Int
  }

  /**
   * Models known by name. Revisions, sizes and context lengths are the same as on Android, from
   * the Google AI Edge Gallery's model allowlist. Both are public (not gated) on Hugging Face, so
   * they can be downloaded without signing in.
   */
  private static let knownModels: [String: ModelSpec] = [
    "gemma-4-e2b-it": huggingFace("litert-community/gemma-4-E2B-it-litert-lm",
        "6e5c4f1e395deb959c494953478fa5cec4b8008f", "gemma-4-E2B-it.litertlm", 2588147712, 4000),
    "gemma-4-e4b-it": huggingFace("litert-community/gemma-4-E4B-it-litert-lm",
        "28299f30ee4d43294517a4ac93abd6163412f07f", "gemma-4-E4B-it.litertlm", 3659530240, 4000),
  ]

  static let shared = LocalModelCache()

  private let lock = NSLock()
  private var downloads = [String: Task<URL, Error>]()   // guarded by lock

  private init() {}

  private static func huggingFace(_ repo: String, _ revision: String, _ fileName: String,
                                  _ sizeInBytes: Int64, _ maxNumTokens: Int) -> ModelSpec {
    let url = URL(string: "https://huggingface.co/\(repo)/resolve/\(revision)/\(fileName)?download=true")!
    return ModelSpec(url: url, fileName: fileName, sizeInBytes: sizeInBytes,
                     maxNumTokens: maxNumTokens)
  }

  /**
   * Determines which model file to use.
   *
   * - Parameter model: the ChatBot's Model property: empty for the default model, the name of a
   *   known model (case-insensitive), or the https URL of a `.litertlm` file
   * - Returns: the model, or nil if it is not recognized
   */
  static func resolve(_ model: String) -> ModelSpec? {
    var name = model.trimmingCharacters(in: .whitespacesAndNewlines)
    if name.isEmpty {
      name = defaultModel
    }
    if name.hasPrefix("https://") {
      guard let url = URL(string: name) else {
        return nil
      }
      let fileName = url.lastPathComponent
      let safe = fileName.range(of: "^[A-Za-z0-9_.\\-]+$", options: .regularExpression) != nil
      if !safe || fileName.contains("..") {
        return nil
      }
      return ModelSpec(url: url, fileName: fileName, sizeInBytes: -1,
                       maxNumTokens: defaultMaxNumTokens)
    }
    return knownModels[name.lowercased()]
  }

  /// Whether a model has already been downloaded completely, so `get` will not download it.
  func isDownloaded(_ spec: ModelSpec) -> Bool {
    guard let file = try? fileFor(spec) else {
      return false
    }
    return LocalModelCache.isComplete(file, spec)
  }

  /**
   * Returns the cached copy of a model, downloading it first if it is not on disk yet.
   *
   * - Parameter spec: the model
   * - Parameter progress: receives the percentage downloaded, on a background thread. If the
   *   same model is already being downloaded for another ChatBot, this waits for that download
   *   and only the other ChatBot sees its progress.
   * - Returns: the model file
   */
  func get(_ spec: ModelSpec, progress: @escaping (Int) -> Void) async throws -> URL {
    let target = try fileFor(spec)
    if LocalModelCache.isComplete(target, spec) {
      return target
    }
    let task = downloadTask(for: target) {
      try await LocalModelCache.download(spec, to: target, progress: progress)
      return target
    }
    defer {
      finished(target)
    }
    return try await task.value
  }

  /// Returns the download of `target` already in progress, or starts a new one.
  private func downloadTask(for target: URL,
                            _ start: @escaping () async throws -> URL) -> Task<URL, Error> {
    lock.lock()
    defer { lock.unlock() }
    if let running = downloads[target.path] {
      return running
    }
    let task = Task(operation: start)
    downloads[target.path] = task
    return task
  }

  private func finished(_ target: URL) {
    lock.lock()
    downloads[target.path] = nil
    lock.unlock()
  }

  private func fileFor(_ spec: ModelSpec) throws -> URL {
    let support = try FileManager.default.url(for: .applicationSupportDirectory,
                                              in: .userDomainMask, appropriateFor: nil,
                                              create: true)
    var root = support.appendingPathComponent(LocalModelCache.cacheDirName, isDirectory: true)
    if !FileManager.default.fileExists(atPath: root.path) {
      try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
      // Models are gigabytes and can be downloaded again, so keep them out of backups.
      var values = URLResourceValues()
      values.isExcludedFromBackup = true
      try? root.setResourceValues(values)
    }
    let digest = Insecure.SHA1.hash(data: Data(spec.url.absoluteString.utf8))
    let hash = digest.map { String(format: "%02x", $0) }.joined()
    return root.appendingPathComponent(hash, isDirectory: true)
        .appendingPathComponent(spec.fileName, isDirectory: false)
  }

  private static func isComplete(_ file: URL, _ spec: ModelSpec) -> Bool {
    let length = fileSize(file)
    return length > 0 && (spec.sizeInBytes < 0 || length == spec.sizeInBytes)
  }

  static func fileSize(_ file: URL) -> Int64 {
    guard let attributes = try? FileManager.default.attributesOfItem(atPath: file.path),
          let size = attributes[.size] as? NSNumber else {
      return -1
    }
    return size.int64Value
  }

  private static func download(_ spec: ModelSpec, to target: URL,
                               progress: @escaping (Int) -> Void) async throws {
    let fileManager = FileManager.default
    let dir = target.deletingLastPathComponent()
    try fileManager.createDirectory(at: dir, withIntermediateDirectories: true)
    let partial = dir.appendingPathComponent(target.lastPathComponent + ".part")
    var existing = max(0, fileSize(partial))
    if spec.sizeInBytes > 0 && existing > spec.sizeInBytes {
      try? fileManager.removeItem(at: partial)
      existing = 0
    }
    if spec.sizeInBytes > 0 {
      try checkFreeSpace(dir, spec.sizeInBytes - existing)
    }

    NSLog("LocalModelCache: downloading %@%@", spec.url.absoluteString,
          existing > 0 ? " from byte \(existing)" : "")
    // Ask iOS for a little more time if the user leaves the app during the download. A download
    // that is cut short is resumed the next time the model is needed.
    let backgroundTime = BackgroundTime()
    await backgroundTime.begin()
    let downloader = ModelDownloader(partial: partial, existing: existing,
                                     expectedSize: spec.sizeInBytes, progress: progress)
    let total: Int64
    do {
      total = try await downloader.run(spec.url)
    } catch {
      await backgroundTime.end()
      throw error
    }
    await backgroundTime.end()

    let length = fileSize(partial)
    if total > 0 && length != total {
      // Keep the partial file so the next attempt resumes where this one stopped.
      throw LocalModelError("The model download was interrupted (\(length) of \(total) bytes). "
          + "Try again to resume it.")
    }
    if spec.sizeInBytes > 0 && length != spec.sizeInBytes {
      try? fileManager.removeItem(at: partial)
      throw LocalModelError("The downloaded model has an unexpected size (\(length) bytes, "
          + "expected \(spec.sizeInBytes)).")
    }
    if fileManager.fileExists(atPath: target.path) {
      try fileManager.removeItem(at: target)
    }
    try fileManager.moveItem(at: partial, to: target)
    NSLog("LocalModelCache: downloaded %@ (%lld bytes)", target.path, length)
  }

  static func checkFreeSpace(_ dir: URL, _ needed: Int64) throws {
    let values = try? dir.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
    guard let available = values?.volumeAvailableCapacityForImportantUsage else {
      return   // Unknown; let the download fail if it runs out of space.
    }
    if available < needed {
      throw LocalModelError("Not enough free storage to download the model: it needs "
          + "\(needed / (1024 * 1024)) MB but only \(available / (1024 * 1024)) MB are free.")
    }
  }
}

/// Asks iOS to keep the app running for a little while if it goes into the background.
private final class BackgroundTime {
  private var id = UIBackgroundTaskIdentifier.invalid

  @MainActor func begin() {
    id = UIApplication.shared.beginBackgroundTask(withName: "Download model") { [weak self] in
      self?.end()
    }
  }

  @MainActor func end() {
    if id != .invalid {
      UIApplication.shared.endBackgroundTask(id)
      id = .invalid
    }
  }
}

/**
 * Downloads a URL into a `.part` file, appending to what is already there when the server
 * honors the Range request. Data is written to disk as it arrives, so the model never has to fit
 * in memory.
 */
private final class ModelDownloader: NSObject, URLSessionDataDelegate {
  private let partial: URL
  private let expectedSize: Int64
  private let progress: (Int) -> Void
  private var existing: Int64
  private var done: Int64 = 0
  private var total: Int64 = -1
  private var lastPercent = -1
  private var handle: FileHandle?
  private var failure: Error?
  private var continuation: CheckedContinuation<Int64, Error>?

  init(partial: URL, existing: Int64, expectedSize: Int64, progress: @escaping (Int) -> Void) {
    self.partial = partial
    self.existing = existing
    self.expectedSize = expectedSize
    self.progress = progress
  }

  /// Runs the download and returns the expected size of the complete file, or -1 if unknown.
  func run(_ url: URL) async throws -> Int64 {
    var request = URLRequest(url: url)
    request.timeoutInterval = 60
    if existing > 0 {
      request.setValue("bytes=\(existing)-", forHTTPHeaderField: "Range")
    }
    let queue = OperationQueue()
    queue.maxConcurrentOperationCount = 1
    let session = URLSession(configuration: .default, delegate: self, delegateQueue: queue)
    defer {
      session.finishTasksAndInvalidate()   // Releases the session's reference to self.
    }
    return try await withCheckedThrowingContinuation { continuation in
      self.continuation = continuation
      session.dataTask(with: request).resume()
    }
  }

  func urlSession(_ session: URLSession, dataTask: URLSessionDataTask,
                  didReceive response: URLResponse,
                  completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
    let status = (response as? HTTPURLResponse)?.statusCode ?? 0
    do {
      if status == 206 && existing > 0 {
        let handle = try FileHandle(forWritingTo: partial)
        handle.seekToEndOfFile()
        self.handle = handle
      } else if status == 200 {
        // The server ignored the Range header (or there was nothing to resume); start over.
        existing = 0
        FileManager.default.createFile(atPath: partial.path, contents: nil)
        handle = try FileHandle(forWritingTo: partial)
      } else if status == 416 && existing > 0 {
        // The partial file does not match what the server has. Start over next time.
        try? FileManager.default.removeItem(at: partial)
        throw LocalModelError("Unable to resume downloading the model. Please try again.")
      } else {
        throw LocalModelError("Unexpected response \(status) downloading "
            + (response.url?.absoluteString ?? "the model"))
      }
      done = existing
      let remaining = response.expectedContentLength
      total = remaining >= 0 ? existing + remaining : expectedSize
      if expectedSize < 0 && remaining >= 0 {
        try LocalModelCache.checkFreeSpace(partial.deletingLastPathComponent(), remaining)
      }
      completionHandler(.allow)
    } catch {
      failure = error
      completionHandler(.cancel)
    }
  }

  func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
    guard let handle = handle, failure == nil else {
      return
    }
    do {
      try handle.write(contentsOf: data)
    } catch {
      failure = error
      dataTask.cancel()
      return
    }
    done += Int64(data.count)
    if total > 0 {
      let percent = Int(done * 100 / total)
      if percent != lastPercent {
        lastPercent = percent
        progress(percent)
      }
    }
  }

  func urlSession(_ session: URLSession, task: URLSessionTask,
                  didCompleteWithError error: Error?) {
    try? handle?.close()
    handle = nil
    guard let continuation = continuation else {
      return
    }
    self.continuation = nil
    if let failure = failure ?? error {
      continuation.resume(throwing: failure)
    } else {
      continuation.resume(returning: total)
    }
  }
}
