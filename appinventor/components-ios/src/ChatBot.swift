// -*- mode: swift; swift-mode:basic-offset: 2; -*-
// Copyright 2023 MIT, All rights reserved.
// Released under the Apache License, Version 2.0
// http://www.apache.org/licenses/LICENSE-2.0

import CoreImage
import Foundation
import Base58Swift

// URL where we can reach the ChatBot
let CHATBOT_HOST: URL! = URL(string:  "https://chatbot.appinventor.mit.edu/")
let kRequestError: Int32 = -1

struct ProviderResponse: Decodable {
  var provider: [String]
  var model: [String:String]
}

open class ChatBot: ProxiedComponent<ChatBot_token, ChatBot_request, ChatBot_response> {
  private static let SERVICE_URL = CHATBOT_HOST.appendingPathComponent("chat/v1")

  /// Provider that runs the model on the device instead of through the ChatBot proxy.
  private static let LOCAL_PROVIDER = "local"

  /// Longest side, in pixels, of pictures sent to the "local" provider (as in the Gallery).
  private static let LOCAL_IMAGE_MAX_SIZE: CGFloat = 1024

  private var _uuid = ""
  private let _localModel = LiteRtLmBridge()

  @objc public init(_ container: ComponentContainer) {
    super.init(container, ChatBot.SERVICE_URL)
  }

  // MARK: Properties

  @objc open var Apikey: String {
    get {
      return ApiKey
    }
    set {
      ApiKey = newValue
    }
  }
  @objc open var Model: String = ""
  @objc open var Provider: String = "chatgpt"
  @objc open var ServiceURL: String = ChatBot.SERVICE_URL.absoluteString {
    didSet {
      guard let url = URL(string: ServiceURL) else {
        return
      }
      super.url = url
    }
  }
  @objc open var System: String = ""

  // MARK: Methods

  @objc open func ResetConversation() {
    _uuid = ""
    _localModel.reset()
  }

  @objc open func Converse(_ message: String) {
    if isLocalProvider {
      converseLocally(message)
      return
    }
    do {
      try doRequest(configuration: {
        $0.uuid = _uuid
        $0.question = message
        if _uuid.isEmpty && !System.isEmpty {
          $0.system = System
        }
        $0.provider = Provider
        if !Model.isEmpty {
          $0.model = Model
        }
      }) {
        if let error = $2 {
          self.ErrorOccurred($0, (error as? ProxyError)?.message ?? error.localizedDescription)
        } else if let response = $1 {
          self._uuid = response.uuid
          self.GotResponse(response.answer)
        }
      }
    } catch {
      self.ErrorOccurred(kRequestError, "\(error)")
    }
  }

  @objc open func ConverseWithImage(_ message: String, _ source: AnyObject) {
    if isLocalProvider {
      converseLocallyWithImage(message, source)
      return
    }
    guard let sourceData = loadImageData(source, resize: 1024) else {
      ErrorOccurred(kUnableToLoadSourceError, "Unable to load source")
      return
    }
    print("Image size: \(sourceData.count)")
    do {
      try doRequest(configuration: {
        $0.uuid = _uuid
        $0.question = message
        if _uuid.isEmpty && !System.isEmpty {
          $0.system = System
        }
        $0.provider = Provider
        if !Model.isEmpty {
          $0.model = Model
        }
        $0.inputimage = sourceData
      }) {
        if let error = $2 {
          self.ErrorOccurred($0, (error as? ProxyError)?.message ?? error.localizedDescription)
        } else if let response = $1 {
          self._uuid = response.uuid
          self.GotResponse(response.answer)
        }
      }
    } catch {
      self.ErrorOccurred(kRequestError, "\(error)")
    }
  }

  @objc open func CreateImage(_ prompt: String) {
    if isLocalProvider {
      ErrorOccurred(kRequestError, "CreateImage is not supported by the \"local\" provider.")
      return
    }
    do {
      try doRequest(configuration: {
        $0.uuid = _uuid
        $0.question = prompt
        $0.doimage = true
        if _uuid.isEmpty && !System.isEmpty {
          $0.system = System
        }
        $0.provider = Provider
        if !Model.isEmpty {
          $0.model = Model
        }
      }) {
        if let error = $2 {
          self.ErrorOccurred($0, (error as? ProxyError)?.message ?? error.localizedDescription)
        } else if let response = $1 {
          self._uuid = response.uuid
          let imagePath: String
          if response.hasOutputimage {
            imagePath = (try? saveImage(response.outputimage)) ?? ""
          } else {
            imagePath = ""
          }
          self.GotResponseWithImage(response.answer, imagePath)
        }
      }
    } catch {
      self.ErrorOccurred(kRequestError, "\(error)")
    }
  }

  @objc open func GetModels() {
    fetchProviders { self.GotModels([String]($0.model.keys)) }
  }

  @objc open func GetProviders() {
    fetchProviders {
      var providers = $0.provider
      if !providers.contains(ChatBot.LOCAL_PROVIDER) {
        providers.append(ChatBot.LOCAL_PROVIDER)
      }
      self.GotProviders(providers)
    }
  }

  private func fetchProviders(_ callback: @escaping (ProviderResponse) -> ()) {
    let session = URLSession.shared
    let task = session.dataTask(with: apiUrl) { data, response, error in
      if let error = error {
        self.ErrorOccurred(Int32((response as? HTTPURLResponse)?.statusCode ?? Int(kRequestError)), "\(error)")
        return
      }
      guard let data = data else {
        self.ErrorOccurred(kRequestError, "No data returned by server")
        return
      }
      do {
        let modelInfo = try JSONDecoder().decode(ProviderResponse.self, from: data)
        callback(modelInfo)
      } catch {
        print("\(error)")
        self.ErrorOccurred(kRequestError, "\(error)")
      }
    }
    task.priority = 1.0
    task.resume()
  }

  /**
   * For the "local" provider: downloads the model if it is not on the device yet, then loads it
   * so that it is ready to answer. LocalModelDownloadProgress reports the download,
   * LocalModelLoading tells whether the model came from the device's cache, and LocalModelReady
   * is fired when it can answer. Converse does all of this by itself if it is needed.
   */
  @objc open func LoadLocalModel() {
    guard let spec = checkLocalModel("LoadLocalModel") else {
      return
    }
    Task.detached {
      do {
        _ = try await self.prepareLocalModel(spec, reportIfLoaded: true, vision: false)
      } catch {
        self.reportLocalError(error)
      }
    }
  }

  /**
   * For the "local" provider: whether the model named by the Model property has already been
   * downloaded to this device, so it does not need to be downloaded again.
   */
  @objc open func IsLocalModelDownloaded() -> Bool {
    guard isLocalProvider, let spec = LocalModelCache.resolve(Model) else {
      return false
    }
    return LocalModelCache.shared.isDownloaded(spec)
  }

  // MARK: Local provider

  private var isLocalProvider: Bool {
    return Provider.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        == ChatBot.LOCAL_PROVIDER
  }

  /**
   * Checks that the "local" provider can be used, reporting ErrorOccurred if not.
   *
   * - Parameter blockName: the block being run, for the error message
   * - Returns: the model to use, or nil if it cannot be used
   */
  private func checkLocalModel(_ blockName: String) -> LocalModelCache.ModelSpec? {
    if !isLocalProvider {
      ErrorOccurred(kRequestError, "\(blockName) only works when the Provider is \"local\".")
      return nil
    }
    guard let spec = LocalModelCache.resolve(Model) else {
      ErrorOccurred(kRequestError, "Unknown local model \"\(Model)\". Leave Model empty to use "
          + "\(LocalModelCache.defaultModel), or use gemma-4-E4B-it or the https URL of a "
          + ".litertlm file.")
      return nil
    }
    return spec
  }

  /**
   * Downloads the model if needed and loads it, reporting progress through
   * LocalModelDownloadProgress, LocalModelLoading and LocalModelReady.
   *
   * - Parameter reportIfLoaded: whether to fire LocalModelReady when the model was already loaded
   * - Parameter vision: whether the model must also be able to see images
   * - Returns: the path of the model file
   */
  private func prepareLocalModel(_ spec: LocalModelCache.ModelSpec, reportIfLoaded: Bool,
                                 vision: Bool) async throws -> String {
    let cache = LocalModelCache.shared
    let fromCache = cache.isDownloaded(spec)
    let path = try await cache.get(spec) { percent in
      self.LocalModelDownloadProgress(Int32(percent))
    }.path
    if !LiteRtLmBridge.isLoaded(path, vision: vision) {
      LocalModelLoading(fromCache)
      try await LiteRtLmBridge.loadModel(path, maxNumTokens: spec.maxNumTokens, vision: vision)
      LocalModelReady(fromCache)
    } else if reportIfLoaded {
      LocalModelReady(fromCache)
    }
    return path
  }

  private func reportLocalError(_ error: Error) {
    NSLog("ChatBot: local model request failed: %@", "\(error)")
    let message = error.localizedDescription
    ErrorOccurred(kRequestError, "Local model error: "
        + (message.isEmpty ? String(describing: type(of: error)) : message))
  }

  /**
   * Answers a question with a model running on the device (the "local" provider). The model is
   * downloaded and cached the first time, then loaded by LiteRT-LM. The answer is reported with
   * GotResponseChunk while it is generated and with GotResponse when it is complete. The
   * conversation's history is kept by LiteRT-LM until ResetConversation is called.
   */
  private func converseLocally(_ question: String) {
    guard let spec = checkLocalModel("Converse") else {
      return
    }
    runLocally(spec, question, nil)
  }

  /**
   * Like `converseLocally`, with a picture the question is about. The picture is scaled down
   * (keeping its shape) and sent as a PNG, as the Google AI Edge Gallery does.
   */
  private func converseLocallyWithImage(_ question: String, _ source: AnyObject) {
    guard let spec = checkLocalModel("ConverseWithImage") else {
      return
    }
    // Encode the picture now, on the main thread, since a Canvas may be drawn on afterwards.
    guard let image = loadImage(source), let png = ChatBot.pngForLocalModel(image) else {
      ErrorOccurred(kUnableToLoadSourceError,
                    "ConverseWithImage needs an Image, a Canvas or the path of an image file.")
      return
    }
    runLocally(spec, question, png)
  }

  /// Runs a local request in the background. `image` is nil for a text-only question.
  private func runLocally(_ spec: LocalModelCache.ModelSpec, _ question: String, _ image: Data?) {
    let system = System
    let localModel = _localModel
    Task.detached {
      do {
        let path = try await self.prepareLocalModel(spec, reportIfLoaded: false,
                                                    vision: image != nil)
        let answer = try await localModel.converse(modelPath: path,
            maxNumTokens: spec.maxNumTokens, system: system, question: question, image: image) {
          chunk, responseSoFar in
          self.GotResponseChunk(chunk, responseSoFar)
        }
        self.GotResponse(answer)
      } catch {
        self.reportLocalError(error)
      }
    }
  }

  /**
   * Encodes a picture as a PNG, scaled so that its longer side is at most LOCAL_IMAGE_MAX_SIZE
   * pixels, like the Gallery. The model works on small images, and full-size camera photos would
   * only cost memory and time.
   */
  private static func pngForLocalModel(_ image: CIImage) -> Data? {
    let extent = image.extent
    guard !extent.isInfinite, extent.width >= 1, extent.height >= 1 else {
      return nil
    }
    var scaled = image
    let longest = max(extent.width, extent.height)
    if longest > LOCAL_IMAGE_MAX_SIZE, let filter = CIFilter(name: "CILanczosScaleTransform") {
      filter.setValue(image, forKey: kCIInputImageKey)
      filter.setValue(LOCAL_IMAGE_MAX_SIZE / longest, forKey: kCIInputScaleKey)
      filter.setValue(1.0, forKey: kCIInputAspectRatioKey)
      scaled = filter.outputImage ?? image
    }
    return ImageBot.context.pngRepresentation(of: scaled, format: .ARGB8,
                                              colorSpace: ImageBot.sRGB)
  }

  // MARK: LifecycleDelegate

  @objc open override func onDelete() {
    super.onDelete()
    _localModel.close()
  }

  @objc open override func onDestroy() {
    super.onDestroy()
    _localModel.close()
  }

  // MARK: Events

  @objc open func GotResponse(_ responseText: String) {
    DispatchQueue.main.async {
      EventDispatcher.dispatchEvent(of: self, called: "GotResponse",
                                    arguments: responseText as NSString)
    }
  }

  @objc open func GotResponseWithImage(_ responseText: String, _ responseImage: String) {
    DispatchQueue.main.async {
      EventDispatcher.dispatchEvent(of: self, called: "GotResponseWithImage",
                                    arguments: responseText as NSString, responseImage as NSString)
    }
  }

  @objc open func ErrorOccurred(_ responseCode: Int32, _ responseText: String) {
    DispatchQueue.main.async {
      if !EventDispatcher.dispatchEvent(of: self, called: "ErrorOccurred",
                                        arguments: responseCode as AnyObject,
                                        responseText as AnyObject) {
        self._form?.dispatchErrorOccurredEvent(self, "ErrorOccurred",
            ErrorMessage.ERROR_CHATBOT_ERROR, responseCode as AnyObject, responseText as AnyObject)
      }
    }
  }

  /// Event fired while the model for the "local" provider is being downloaded, with the
  /// percentage downloaded so far.
  @objc open func LocalModelDownloadProgress(_ percent: Int32) {
    DispatchQueue.main.async {
      EventDispatcher.dispatchEvent(of: self, called: "LocalModelDownloadProgress",
                                    arguments: NSNumber(value: percent))
    }
  }

  /// Event fired when the model for the "local" provider starts loading into memory. fromCache
  /// is true if the model was already on the device and false if it was just downloaded.
  @objc open func LocalModelLoading(_ fromCache: Bool) {
    DispatchQueue.main.async {
      EventDispatcher.dispatchEvent(of: self, called: "LocalModelLoading",
                                    arguments: fromCache as NSNumber)
    }
  }

  /// Event fired when the model for the "local" provider is loaded and ready to answer.
  @objc open func LocalModelReady(_ fromCache: Bool) {
    DispatchQueue.main.async {
      EventDispatcher.dispatchEvent(of: self, called: "LocalModelReady",
                                    arguments: fromCache as NSNumber)
    }
  }

  /// Event fired while the "local" provider is writing its answer, each time a little more text
  /// is ready. GotResponse is fired with the complete answer at the end.
  @objc open func GotResponseChunk(_ chunk: String, _ responseSoFar: String) {
    DispatchQueue.main.async {
      EventDispatcher.dispatchEvent(of: self, called: "GotResponseChunk",
                                    arguments: chunk as NSString, responseSoFar as NSString)
    }
  }

  @objc open func GotModels(_ models: [String]) {
    DispatchQueue.main.async {
      EventDispatcher.dispatchEvent(of: self, called: "GotModels", arguments: models as NSArray)
    }
  }

  @objc open func GotProviders(_ providers: [String]) {
    DispatchQueue.main.async {
      EventDispatcher.dispatchEvent(of: self, called: "GotProviders", arguments: providers as NSArray)
    }
  }
}

extension ChatBot_request: HasToken {
  public typealias T = ChatBot_token
}

extension ChatBot_response: HasResponse {
  public typealias T = String

  public var response: String {
    return self.answer
  }
}
