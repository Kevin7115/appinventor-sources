# LiteRT-LM for iOS

The ChatBot component's `local` provider runs Gemma on the device with
[LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM). This folder is a local Swift package
that AIComponentKit, AICompanionApp and PlayerApp link against. Each of the three projects refers
to it as a local package (`relativePath = components-ios/LiteRTLM`), and the two apps also embed
it.

- `Sources/LiteRTLM` is LiteRT-LM's Swift API, copied unchanged from the `swift` directory of
  LiteRT-LM v0.20.2 (commit 5a1cfa11ddc9c46c81a9641224ab4204c1ae8f83). Tests and the Apple
  Foundation Models adapter were left out. These files are Apache 2.0
  licensed; see `LICENSE`.
- `CLiteRTLM` is Google's prebuilt runtime (`CLiteRTLM.xcframework`, arm64 for devices and the
  simulator). Xcode downloads it when it resolves packages and checks its checksum. It is the
  binary LiteRT-LM v0.20.2's own `Package.swift` uses.

Why the package is copied instead of added from GitHub:

- Swift Package Manager clones a remote package's whole Git history, and the LiteRT-LM repository
  is about 900 MB. This package only downloads the 94 MB runtime.
- The library product is declared `dynamic`, so the framework and both apps can link it without
  duplicating its code. LiteRT-LM's own package uses the default (static) type.

## Updating

1. Copy the non-test `.swift` files from the new release's `swift` directory into
   `Sources/LiteRTLM`.
2. Copy the `binaryTarget` URL and checksum for `CLiteRTLM` from that release's `Package.swift`.
3. Update the version and commit above.
