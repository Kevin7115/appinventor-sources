# R8 rules used by the LiteRtLm target in appinventor/components/build.xml.
#
# LiteRT-LM and its Kotlin runtime are merged into the classes.jar of the litertlm.aar that the
# build server packages. Nothing is removed, renamed or optimized; the only change is that
# annotations are dropped (they are not listed in -keepattributes below).
#
# Why: apps (and the Companion) with a min SDK below 21 use legacy multidex, and D8 then forces
# every class that carries a runtime annotation with an enum value into the main dex file. Kotlin
# marks thousands of stdlib members with @Deprecated(level = ...), which pulls classes such as
# kotlin.collections.ArraysKt___ArraysKt into the main dex and overflows its 64K method limit.
#
# Nothing used by ChatBot reads these annotations at run time: the native library only looks up
# LiteRT-LM and java.lang classes, and LiteRT-LM's annotation-driven tool calling is not used
# (it also needs kotlin-reflect, which is not included).

-keep class ** { *; }
-dontoptimize
-dontobfuscate
-keepattributes Signature,InnerClasses,EnclosingMethod,Exceptions,SourceFile,LineNumberTable,MethodParameters

# Optional dependencies that are not packaged (kotlin-reflect, JVM-only coroutine debug agent).
-dontwarn **
