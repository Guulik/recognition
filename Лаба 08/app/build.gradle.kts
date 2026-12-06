plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}
if (file("google-services.json").isFile) {
    apply(plugin = "com.google.gms.google-services")
}
android {
    namespace = "ru.lab.modelupdate"
    compileSdk = 35
    defaultConfig {
        applicationId = "ru.lab.modelupdate"
        minSdk = 23
        targetSdk = 35
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}
kotlin { jvmToolchain(17) }
dependencies {
    implementation("com.google.firebase:firebase-ml-modeldownloader:26.1.1")
    implementation("org.tensorflow:tensorflow-lite:2.17.0")
}
