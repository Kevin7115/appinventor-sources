// swift-tools-version: 5.9
// Copyright 2026 MIT, All rights reserved
// Released under the Apache License, Version 2.0
// http://www.apache.org/licenses/LICENSE-2.0

// LiteRT-LM (https://github.com/google-ai-edge/LiteRT-LM) for the ChatBot component's "local"
// provider. See README.md for why this is a local copy of the package.

import PackageDescription

let package = Package(
  name: "LiteRTLM",
  platforms: [
    .iOS(.v15),
  ],
  products: [
    // Dynamic, so AIComponentKit, the Companion and PlayerApp can all link it without each
    // getting a copy. Apps embed it, and Xcode embeds CLiteRTLM.framework with it.
    .library(
      name: "LiteRTLM",
      type: .dynamic,
      targets: ["LiteRTLM"]
    ),
  ],
  targets: [
    // Google's prebuilt LiteRT-LM runtime, the same binary that LiteRT-LM v0.20.2's own
    // Package.swift uses. Xcode downloads it (about 94 MB) and checks it against the checksum.
    .binaryTarget(
      name: "CLiteRTLM",
      url:
        "https://github.com/google-ai-edge/LiteRT-LM/releases/download/v0.20.1/CLiteRTLM.xcframework.zip",
      checksum: "f7f688d9e76d3648a947f1fa750b4435798fedb6aa15d02df617ead4ef5c9d28"
    ),
    // LiteRT-LM's Swift API, copied unchanged from LiteRT-LM v0.20.2's swift directory.
    .target(
      name: "LiteRTLM",
      dependencies: ["CLiteRTLM"],
      path: "Sources/LiteRTLM"
    ),
  ]
)
