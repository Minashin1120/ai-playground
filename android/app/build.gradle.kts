import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
    id("io.github.takahirom.roborazzi")
}
val releaseVersion = Properties().apply {
    rootProject.file("version.properties").inputStream().use { load(it) }
}
val releaseAbis = providers.gradleProperty("releaseAbis").orNull
    ?.split(",")
    ?.map { it.trim() }
    ?.filter { it.isNotEmpty() }
    ?.takeIf { it.isNotEmpty() }
    ?: listOf("arm64-v8a", "armeabi-v7a")
android {
    namespace = "com.minashin1120.aiplayground"
    compileSdk {
        version = release(37) {
            minorApiLevel = 2
        }
    }
    // Must match the NDK r30 toolchain used to compile prebuilt ncnn-20261020-android-vulkan.
    ndkVersion = "30.0.16248370"
    defaultConfig {
        applicationId = "com.minashin1120.aiplayground"
        minSdk = 26
        targetSdk = 37
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        versionCode = releaseVersion.getProperty("VERSION_CODE").toInt()
        versionName = releaseVersion.getProperty("VERSION_NAME")
        buildConfigField("String", "BASE_URL", "\"https://ai.minashin1120.com/\"")
        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++17", "-O3")
            }
        }
    }
    flavorDimensions += "runtime"
    productFlavors {
        create("standard") {
            dimension = "runtime"
            buildConfigField("boolean", "EMBEDDED_PYTHON_ENABLED", "false")
            buildConfigField("String", "APP_EDITION", "\"standard\"")
        }
        create("python") {
            dimension = "runtime"
            buildConfigField("boolean", "EMBEDDED_PYTHON_ENABLED", "true")
            buildConfigField("String", "APP_EDITION", "\"python\"")
        }
    }
    sourceSets {
        getByName("python") {
            assets.srcDir(layout.buildDirectory.dir("generated/pyodideAssets"))
        }
    }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
        }
    }
    signingConfigs {
        create("sharedDebug") {
            val fixedKey = rootProject.file("ci/debug.keystore")
            if (!fixedKey.isFile || fixedKey.length() == 0L) {
                throw GradleException("ci/debug.keystore is missing or empty. Run Android CI on main once; never generate a replacement locally.")
            }
            storeFile = fixedKey
            storePassword = "android"
            keyAlias = "androiddebugkey"
            keyPassword = "android"
        }
    }
    buildTypes {
        debug {
            signingConfig = signingConfigs.getByName("sharedDebug")
            // Keep x86_64 in debug builds for CI emulator device tests.
            ndk { abiFilters += listOf("arm64-v8a", "armeabi-v7a", "x86_64") }
        }
        release {
            signingConfig = signingConfigs.getByName("sharedDebug")
            isMinifyEnabled = false
            // Ship real-device ARM ABIs only (or a single ABI when CI passes -PreleaseAbis=<abi>).
            ndk { abiFilters += releaseAbis }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    buildFeatures { compose = true; buildConfig = true }
    packaging {
        resources.excludes += "/META-INF/{AL2.0,LGPL2.1}"
        jniLibs {
            // Direct GitHub APK distribution does not have Play Store transfer compression;
            // DEFLATE-compressing native libraries cuts the download size dramatically.
            useLegacyPackaging = true
        }
    }
    // CI runs the full lintRelease, so assembleRelease does not repeat its vital subset.
    lint { abortOnError = true; checkReleaseBuilds = false }
    // Robolectric screenshot tests (Roborazzi) render Compose with the app resources on the JVM.
    testOptions { unitTests { isIncludeAndroidResources = true } }
}
dependencies {
    implementation(platform("androidx.compose:compose-bom:2025.08.00"))
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-text-google-fonts")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.9.2")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.2")
    implementation("androidx.browser:browser:1.9.0")
    implementation("androidx.core:core-ktx:1.16.0")
    implementation("androidx.fragment:fragment-ktx:1.9.0")
    implementation("androidx.camera:camera-camera2:1.6.2")
    implementation("androidx.camera:camera-lifecycle:1.6.2")
    implementation("androidx.camera:camera-view:1.6.2")
    implementation("androidx.exifinterface:exifinterface:1.4.2")
    implementation("androidx.credentials:credentials:1.6.0")
    implementation("androidx.credentials:credentials-play-services-auth:1.6.0")
    implementation("com.google.android.gms:play-services-auth:21.6.0")
    implementation("com.google.android.play:integrity:1.5.0")
    implementation("com.google.android.libraries.identity.googleid:googleid:1.2.0")
    implementation("com.squareup.okhttp3:okhttp:5.3.0")
    implementation("com.squareup.okhttp3:okhttp-dnsoverhttps:5.3.0")
    // Inline <svg> in answers (Web `.svg-render-box`); it never loads external references.
    implementation("com.caverock:androidsvg-aar:1.4")
    // Local on-device Waifu2x / Real-ESRGAN / Anime Denoise (ONNX Runtime Android with Vulkan WebGPU EP & KleidiAI, MIT License).
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
    debugImplementation("androidx.compose.ui:ui-tooling")
    debugImplementation("androidx.compose.ui:ui-test-manifest")
    androidTestImplementation(platform("androidx.compose:compose-bom:2025.08.00"))
    androidTestImplementation("androidx.compose.ui:ui-test-junit4")
    // Compose's transitive Espresso version uses an InputManager API removed in SDK 37.
    androidTestImplementation("androidx.test.espresso:espresso-core:3.7.0")
    androidTestImplementation("androidx.test:runner:1.7.0")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
    testImplementation("com.squareup.okhttp3:mockwebserver3:5.3.0")
    testImplementation(platform("androidx.compose:compose-bom:2025.08.00"))
    testImplementation("androidx.compose.ui:ui-test-junit4")
    testImplementation("org.robolectric:robolectric:4.17")
    testImplementation("io.github.takahirom.roborazzi:roborazzi:1.75.0")
    testImplementation("io.github.takahirom.roborazzi:roborazzi-compose:1.75.0")
}

// Print failing test names, messages and causes in the CI log so a failure can be
// diagnosed from the log alone instead of downloading the HTML report.
tasks.withType<Test>().configureEach {
    // Direct Robolectric dependency downloads to Google's Maven Central mirror to avoid
    // Maven Central rate limiting (HTTP 429) and intermittent timeouts on CI runners.
    systemProperty("robolectric.dependency.repo.url", "https://maven-central.storage-download.googleapis.com/maven2")
    systemProperty("robolectric.dependency.repo.id", "google-maven-central")
    testLogging {
        events("failed")
        exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
        showStackTraces = true
        showExceptions = true
        showCauses = true
    }
}

