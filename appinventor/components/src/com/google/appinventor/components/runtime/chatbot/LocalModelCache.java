// -*- mode: java; c-basic-offset: 2; -*-
// Copyright 2026 MIT, All rights reserved
// Released under the Apache License, Version 2.0
// http://www.apache.org/licenses/LICENSE-2.0

package com.google.appinventor.components.runtime.chatbot;

import android.content.Context;
import android.util.Log;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.Charset;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Pattern;

/**
 * Downloads on-device language models (LiteRT-LM {@code .litertlm} files) the first time they are
 * needed and keeps them on disk, so later conversations, components and (in the Companion)
 * projects reuse the same copy.
 *
 * <p>Modeled on PersonalImageClassifier's TransferModelCache: each model lives in a directory
 * named after a hash of its download URL, a download is written to a {@code .part} file that is
 * renamed into place once complete, and concurrent requests for the same file are serialized.
 * Two differences, both because these models are gigabytes in size:
 * <ul>
 *   <li>Models are kept in the app's files directory instead of its cache directory, which
 *       Android may clear when storage runs low.</li>
 *   <li>An interrupted download is resumed with an HTTP Range request instead of restarted.</li>
 * </ul>
 */
public final class LocalModelCache {
  private static final String LOG_TAG = "LocalModelCache";
  private static final String CACHE_DIR_NAME = "litertlm-models";
  private static final int CONNECT_TIMEOUT_MS = 15000;
  private static final int READ_TIMEOUT_MS = 60000;
  private static final int HTTP_RANGE_NOT_SATISFIABLE = 416;
  private static final Pattern SAFE_FILE_NAME = Pattern.compile("[A-Za-z0-9_.\\-]+");

  /** Context window used for models given by URL, matching the Gallery's Gemma 4 default. */
  private static final int DEFAULT_MAX_NUM_TOKENS = 4000;

  /** The model used when the ChatBot's Model property is empty. */
  public static final String DEFAULT_MODEL = "gemma-4-E2B-it";

  /** Receives download progress. Called on the downloading thread. */
  public interface ProgressListener {
    void onProgress(int percent);
  }

  /** A model that can be downloaded and run with LiteRT-LM. */
  public static final class ModelSpec {
    private final String url;
    private final String fileName;
    private final long sizeInBytes;   // -1 if unknown
    private final int maxNumTokens;

    private ModelSpec(String url, String fileName, long sizeInBytes, int maxNumTokens) {
      this.url = url;
      this.fileName = fileName;
      this.sizeInBytes = sizeInBytes;
      this.maxNumTokens = maxNumTokens;
    }

    /** The maximum number of tokens (prompt plus reply) the engine is configured for. */
    public int getMaxNumTokens() {
      return maxNumTokens;
    }
  }

  /**
   * Models known by name. Revisions, sizes and context lengths match the Google AI Edge Gallery's
   * model allowlist (gallery/model_allowlists/1_0_23.json). Both are public (not gated) on Hugging
   * Face, so they can be downloaded without signing in.
   */
  private static final Map<String, ModelSpec> KNOWN_MODELS = new HashMap<>();
  static {
    KNOWN_MODELS.put("gemma-4-e2b-it", huggingFace("litert-community/gemma-4-E2B-it-litert-lm",
        "6e5c4f1e395deb959c494953478fa5cec4b8008f", "gemma-4-E2B-it.litertlm",
        2588147712L, 4000));
    KNOWN_MODELS.put("gemma-4-e4b-it", huggingFace("litert-community/gemma-4-E4B-it-litert-lm",
        "28299f30ee4d43294517a4ac93abd6163412f07f", "gemma-4-E4B-it.litertlm",
        3659530240L, 4000));
  }

  private static final Map<String, Object> LOCKS = new HashMap<>();

  private final File root;

  public LocalModelCache(Context context) {
    this.root = new File(context.getFilesDir(), CACHE_DIR_NAME);
  }

  private static ModelSpec huggingFace(String repo, String revision, String fileName,
      long sizeInBytes, int maxNumTokens) {
    String url = "https://huggingface.co/" + repo + "/resolve/" + revision + "/" + fileName
        + "?download=true";
    return new ModelSpec(url, fileName, sizeInBytes, maxNumTokens);
  }

  /**
   * Determines which model file to use.
   *
   * @param model the ChatBot's Model property: empty for the default model, the name of a known
   *     model (case-insensitive), or the https URL of a {@code .litertlm} file
   * @return the model, or null if it is not recognized
   */
  public static ModelSpec resolve(String model) {
    String name = model == null ? "" : model.trim();
    if (name.isEmpty()) {
      name = DEFAULT_MODEL;
    }
    if (name.startsWith("https://")) {
      String path = name;
      int end = path.length();
      int query = path.indexOf('?');
      if (query >= 0) {
        end = query;
      }
      int fragment = path.indexOf('#');
      if (fragment >= 0 && fragment < end) {
        end = fragment;
      }
      path = path.substring(0, end);
      String fileName = path.substring(path.lastIndexOf('/') + 1);
      if (!SAFE_FILE_NAME.matcher(fileName).matches() || fileName.contains("..")) {
        return null;
      }
      return new ModelSpec(name, fileName, -1, DEFAULT_MAX_NUM_TOKENS);
    }
    return KNOWN_MODELS.get(name.toLowerCase(Locale.ROOT));
  }

  /**
   * Returns the cached copy of a model, downloading it first if it is not on disk yet.
   *
   * @param spec the model
   * @param listener receives progress while downloading, may be null
   * @return the model file
   * @throws IOException if the model cannot be downloaded or stored
   */
  public File get(ModelSpec spec, ProgressListener listener) throws IOException {
    File target = fileFor(spec);
    if (isComplete(target, spec)) {
      return target;
    }
    synchronized (lockFor(target.getPath())) {
      if (isComplete(target, spec)) {
        return target;
      }
      download(spec, target, listener);
    }
    return target;
  }

  /**
   * Whether a model has already been downloaded completely, so {@link #get} will return it
   * without downloading anything.
   */
  public boolean isDownloaded(ModelSpec spec) {
    return isComplete(fileFor(spec), spec);
  }

  private File fileFor(ModelSpec spec) {
    return new File(new File(root, hash(spec.url)), spec.fileName);
  }

  private static boolean isComplete(File file, ModelSpec spec) {
    return file.isFile() && file.length() > 0
        && (spec.sizeInBytes < 0 || file.length() == spec.sizeInBytes);
  }

  private static Object lockFor(String key) {
    synchronized (LOCKS) {
      Object lock = LOCKS.get(key);
      if (lock == null) {
        lock = new Object();
        LOCKS.put(key, lock);
      }
      return lock;
    }
  }

  private static void download(ModelSpec spec, File target, ProgressListener listener)
      throws IOException {
    File dir = target.getParentFile();
    if (!dir.isDirectory() && !dir.mkdirs()) {
      throw new IOException("Unable to create " + dir);
    }
    File partial = new File(dir, target.getName() + ".part");
    long existing = partial.isFile() ? partial.length() : 0;
    if (spec.sizeInBytes > 0 && existing > spec.sizeInBytes) {
      deleteQuietly(partial);
      existing = 0;
    }
    if (spec.sizeInBytes > 0) {
      checkFreeSpace(dir, spec.sizeInBytes - existing);
    }

    Log.d(LOG_TAG, "Downloading " + spec.url + (existing > 0 ? " from byte " + existing : ""));
    HttpURLConnection connection = (HttpURLConnection) new URL(spec.url).openConnection();
    connection.setConnectTimeout(CONNECT_TIMEOUT_MS);
    connection.setReadTimeout(READ_TIMEOUT_MS);
    if (existing > 0) {
      connection.setRequestProperty("Range", "bytes=" + existing + "-");
    }
    try {
      int status = connection.getResponseCode();
      boolean append;
      if (status == HttpURLConnection.HTTP_PARTIAL && existing > 0) {
        append = true;
      } else if (status == HttpURLConnection.HTTP_OK) {
        append = false;   // The server ignored the Range header; start over.
        existing = 0;
      } else if (status == HTTP_RANGE_NOT_SATISFIABLE && existing > 0) {
        // The partial file does not match what the server has. Start over next time.
        deleteQuietly(partial);
        throw new IOException("Unable to resume downloading the model. Please try again.");
      } else {
        throw new IOException("Unexpected response " + status + " downloading " + spec.url);
      }

      long remaining = parseLength(connection.getHeaderField("Content-Length"));
      long total = remaining >= 0 ? existing + remaining : spec.sizeInBytes;
      if (spec.sizeInBytes < 0 && remaining >= 0) {
        checkFreeSpace(dir, remaining);
      }

      try (InputStream in = connection.getInputStream();
           OutputStream out = new FileOutputStream(partial, append)) {
        byte[] buffer = new byte[64 * 1024];
        long done = existing;
        int lastPercent = -1;
        int read;
        while ((read = in.read(buffer)) != -1) {
          out.write(buffer, 0, read);
          done += read;
          if (listener != null && total > 0) {
            int percent = (int) (done * 100 / total);
            if (percent != lastPercent) {
              lastPercent = percent;
              listener.onProgress(percent);
            }
          }
        }
      }

      long length = partial.length();
      if (total > 0 && length != total) {
        // Keep the partial file so the next attempt resumes where this one stopped.
        throw new IOException("The model download was interrupted (" + length + " of " + total
            + " bytes). Try again to resume it.");
      }
      if (spec.sizeInBytes > 0 && length != spec.sizeInBytes) {
        deleteQuietly(partial);
        throw new IOException("The downloaded model has an unexpected size (" + length
            + " bytes, expected " + spec.sizeInBytes + ").");
      }
      if (!partial.renameTo(target)) {
        throw new IOException("Unable to store " + target);
      }
      Log.d(LOG_TAG, "Downloaded " + target + " (" + length + " bytes)");
    } finally {
      connection.disconnect();
    }
  }

  private static void checkFreeSpace(File dir, long needed) throws IOException {
    long available = dir.getUsableSpace();
    if (available < needed) {
      throw new IOException("Not enough free storage to download the model: it needs "
          + (needed / (1024 * 1024)) + " MB but only " + (available / (1024 * 1024))
          + " MB are free.");
    }
  }

  private static long parseLength(String value) {
    if (value == null) {
      return -1;
    }
    try {
      return Long.parseLong(value.trim());
    } catch (NumberFormatException e) {
      return -1;
    }
  }

  private static void deleteQuietly(File file) {
    if (file.exists() && !file.delete()) {
      Log.w(LOG_TAG, "Unable to remove " + file);
    }
  }

  private static String hash(String value) {
    try {
      MessageDigest digest = MessageDigest.getInstance("SHA-1");
      byte[] bytes = digest.digest(value.getBytes(Charset.forName("UTF-8")));
      StringBuilder hex = new StringBuilder();
      for (byte b : bytes) {
        hex.append(String.format("%02x", b));
      }
      return hex.toString();
    } catch (NoSuchAlgorithmException e) {
      throw new IllegalStateException(e);
    }
  }
}
