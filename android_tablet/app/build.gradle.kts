plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

// -Pemulator: x86_64 build for the emulator (CPU only, no NPU)
val emulator = project.hasProperty("emulator")

android {
    namespace = "com.project3.faceantispoof"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.project3.faceantispoof.tablet"
        minSdk = 28
        targetSdk = 35
        versionCode = 2
        versionName = "2.0-tablet"
        // Qualcomm's QNN libraries exist for 64-bit ARM only
        ndk { abiFilters += if (emulator) listOf("x86_64") else listOf("arm64-v8a") }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    buildFeatures {
        compose = true
        buildConfig = true
    }
    androidResources { noCompress += listOf("onnx", "bin") }
    // the NPU driver needs the QNN libraries as files on disk, not inside the APK
    packaging { jniLibs { useLegacyPackaging = true } }
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2025.01.00")
    implementation(composeBom)
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")
    implementation("androidx.activity:activity-compose:1.10.0")
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")

    testImplementation("junit:junit:4.13.2")

    val camerax = "1.4.2"
    implementation("androidx.camera:camera-core:$camerax")
    implementation("androidx.camera:camera-camera2:$camerax")
    implementation("androidx.camera:camera-lifecycle:$camerax")

    implementation(
        if (emulator) "com.microsoft.onnxruntime:onnxruntime-android:1.31.1"
        else "com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0"
    )
}
