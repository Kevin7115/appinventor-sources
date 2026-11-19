// -*- mode: java; c-basic-offset: 2; -*-
// Copyright 2024 MIT, All rights reserved
// Released under the Apache License, Version 2.0
// http://www.apache.org/licenses/LICENSE-2.0

package com.google.appinventor.client.editor.youngandroid.properties;

// import static com.google.appinventor.client.Ode.MESSAGES;
import static com.google.appinventor.client.utils.Promise.reject;
import static com.google.appinventor.client.utils.Promise.rejectWithReason;
import static com.google.appinventor.client.utils.Promise.resolve;

import com.google.appinventor.client.Ode;
import com.google.appinventor.client.utils.Promise;
import com.google.appinventor.client.utils.Promise.RejectCallback;
import com.google.appinventor.client.utils.Promise.ResolveCallback;

import com.google.appinventor.client.widgets.properties.ChoicePropertyEditor;

import com.google.appinventor.common.version.AppInventorFeatures;

import com.google.gwt.json.client.JSONArray;
import com.google.gwt.json.client.JSONObject;
import com.google.gwt.json.client.JSONParser;
import com.google.gwt.http.client.Request;
import com.google.gwt.http.client.RequestBuilder;
import com.google.gwt.http.client.RequestCallback;
import com.google.gwt.http.client.RequestException;
import com.google.gwt.http.client.Response;

import com.google.gwt.user.client.Window;

import java.util.ArrayList;
import java.util.List;
import java.util.logging.Logger;

/**
 * Property editor for chatbot provider property
 *
 */
public class YoungAndroidChatbotProviderPropertyEditor extends ChoicePropertyEditor {
  private static final Logger LOG = Logger.getLogger(YoungAndroidChatbotProviderPropertyEditor.class.getName());

  /**
   * Provider that runs the model on the device (see ChatBot.java). It is not served by the
   * ChatBot proxy, so it is added to the proxy's list here.
   */
  private static final String LOCAL_PROVIDER = "local";

  private static final Promise<Choice[]> choicePromise = new Promise<Choice[]>((resolve, reject) -> {
      String url = AppInventorFeatures.chatBotHost() + "model_list/v1";
      RequestBuilder builder = new RequestBuilder(RequestBuilder.GET, url);

      try {
        Request response = builder.sendRequest(null, new RequestCallback() {
          @Override
          public void onError(Request request, Throwable exception) {
            // The local provider does not need the proxy, so it stays available.
            LOG.warning("Unable to fetch ChatBot providers: " + exception.getMessage());
            resolve.apply(localOnly());
          }

          @Override
          public void onResponseReceived(Request request, Response response) {
            try {
              int statusCode = response.getStatusCode();
              if (statusCode != Response.SC_OK) {
                LOG.warning("Unable to fetch ChatBot providers: Bad Response Code " + statusCode);
                resolve.apply(localOnly());
                return;
              }
              String choiceInfo = response.getText();
              setChatProxInfo(choiceInfo);
              String choiceString = getChatProxyInfo("provider");
              JSONArray providerArray = JSONParser.parse(choiceString).isArray();
              List<Choice> values = new ArrayList<>();
              boolean hasLocal = false;
              for (int i = 0; i < providerArray.size(); i++) {
                String value = providerArray.get(i).isString().stringValue();
                values.add(new Choice(value, value));
                hasLocal |= LOCAL_PROVIDER.equals(value);
              }
              if (!hasLocal) {
                values.add(new Choice(LOCAL_PROVIDER, LOCAL_PROVIDER));
              }
              resolve.apply(values.toArray(new Choice[0]));
            } catch (Exception e) {
              reject.apply(new Promise.WrappedException(e));
            }
          }
        });
      } catch (RequestException e) {
        reject.apply(new Promise.WrappedException(e));
      }
    });

  private static Choice[] localOnly() {
    return new Choice[] { new Choice(LOCAL_PROVIDER, LOCAL_PROVIDER) };
  }

  public YoungAndroidChatbotProviderPropertyEditor() {
    super(choicePromise);
  }

  private static native String getChatProxyInfo(String item) /*-{
    if (top.chatproxyinfo) {
      return JSON.stringify(top.chatproxyinfo[item]);
    }
  }-*/;

  private static native void setChatProxInfo(String info) /*-{
    top.chatproxyinfo = JSON.parse(info);
  }-*/;

}
