// -*- mode: java; c-basic-offset: 2; -*-
// Copyright © 2020-2025 Massachusetts Institute of Technology, All rights reserved.
// Released under the Apache License, Version 2.0
// http://www.apache.org/licenses/LICENSE-2.0

package com.google.appinventor.buildserver.tasks.ios;

import com.dd.plist.NSArray;
import com.dd.plist.NSDictionary;
import com.dd.plist.NSObject;
import com.google.appinventor.buildserver.TaskResult;
import com.google.appinventor.buildserver.context.IosCompilerContext;
import com.google.appinventor.buildserver.interfaces.BuildType;
import com.google.appinventor.buildserver.interfaces.IosTask;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.PrintStream;

@BuildType(ipa = true, asc = true)
public class CreateEntitlements implements IosTask {
  private static final String CHATBOT_COMPONENT =
      "com.google.appinventor.components.runtime.ChatBot";

  /**
   * Lets the app use more memory before iOS stops it. ChatBot's "local" provider loads a model
   * of several gigabytes into memory.
   */
  static final String INCREASED_MEMORY_LIMIT =
      "com.apple.developer.kernel.increased-memory-limit";

  @Override
  public TaskResult execute(IosCompilerContext context) {
    String filename = context.getProject().getProjectName() + ".app.xcent";
    File entitlements = new File(context.getPaths().getTmpDir(), filename);
    context.setEntitlements(entitlements);
    NSDictionary root = new NSDictionary();
    root.put("application-identifier", context.getAppId());
    root.put("com.apple.developer.team-identifier", context.getTeamId());
    root.put("get-task-allow", false);
    NSArray keychainGroups = new NSArray(
        NSObject.fromJavaObject(context.getAppId())
    );
    root.put("keychain-access-groups", keychainGroups);
    if (context.getSimpleCompTypes().contains(CHATBOT_COMPONENT)
        && profileAllows(context.getProvisioningProfile(), INCREASED_MEMORY_LIMIT)) {
      root.put(INCREASED_MEMORY_LIMIT, true);
    }
    try (PrintStream out = new PrintStream(new FileOutputStream(entitlements))) {
      out.print(root.toXMLPropertyList());
      return TaskResult.generateSuccess();
    } catch (IOException e) {
      return TaskResult.generateError(e);
    }
  }

  /**
   * Whether a provisioning profile grants an entitlement. An app whose signature claims an
   * entitlement its profile does not grant cannot be installed, so optional entitlements are
   * only added when the App ID has the capability enabled.
   */
  private static boolean profileAllows(NSDictionary profile, String entitlement) {
    if (profile == null) {
      return false;
    }
    NSObject granted = profile.get("Entitlements");
    return granted instanceof NSDictionary && ((NSDictionary) granted).containsKey(entitlement);
  }
}
