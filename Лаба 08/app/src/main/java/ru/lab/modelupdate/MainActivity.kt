package ru.lab.modelupdate

import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import com.google.firebase.FirebaseApp
import com.google.firebase.ml.modeldownloader.CustomModelDownloadConditions
import com.google.firebase.ml.modeldownloader.DownloadType
import com.google.firebase.ml.modeldownloader.FirebaseModelDownloader
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest

class MainActivity : Activity() {
    private lateinit var status: TextView
    private var active: LoadedModel? = null
    private val remoteName = "image_classifier"
    private val preferences by lazy { getSharedPreferences("models", MODE_PRIVATE) }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        status = TextView(this)
        setContentView(LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(24, 32, 24, 24)
            addView(status)
            addView(Button(context).apply {
                text = "Загрузить последнюю версию"
                setOnClickListener { updateModel() }
            })
            addView(Button(context).apply {
                text = "Выбрать изображение"
                setOnClickListener {
                    startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                        addCategory(Intent.CATEGORY_OPENABLE)
                        type = "image/*"
                    }, 1)
                }
            })
        })
        runCatching {
            val baseline = File(filesDir, "baseline.tflite")
            if (!baseline.exists()) {
                assets.open("baseline.tflite").use { input ->
                    baseline.outputStream().use { output -> input.copyTo(output) }
                }
            }
            val savedPath = preferences.getString("active_remote_path", null)
            val restored = savedPath != null && runCatching {
                activate(File(savedPath), "Сохранённая удалённая модель")
            }.isSuccess
            if (!restored) activate(baseline, "Локальная модель")
        }.onFailure { status.text = "Локальная модель недоступна: ${it.message}" }
    }

    private fun activate(file: File, source: String) {
        val replacement = LoadedModel.open(file)
        active?.close()
        active = replacement
        status.text = "$source • SHA-256 ${replacement.hash.take(16)}"
    }

    private fun updateModel() {
        if (FirebaseApp.getApps(this).isEmpty()) {
            status.text = "Добавьте конфигурацию Firebase для удалённого обновления."
            return
        }
        status.text = "Проверяется последняя версия…"
        val conditions = CustomModelDownloadConditions.Builder().build()
        FirebaseModelDownloader.getInstance()
            .getModel(remoteName, DownloadType.LATEST_MODEL, conditions)
            .addOnSuccessListener(this) { model ->
                runCatching {
                    val file = requireNotNull(model?.file)
                    activate(file, "Удалённая модель")
                    preferences.edit().putString("active_remote_path", file.absolutePath).apply()
                }.onFailure { status.text = "Обновление не применено: ${it.message}" }
            }.addOnFailureListener(this) {
                status.text = "Обновление недоступно: ${it.localizedMessage}"
            }
    }

    @Deprecated("Используется системный выбор документа с результатом Activity")
    override fun onActivityResult(code: Int, result: Int, data: Intent?) {
        super.onActivityResult(code, result, data)
        val uri = data?.data ?: return
        if (code != 1 || result != RESULT_OK) return
        runCatching {
            val model = requireNotNull(active) { "Сначала загрузите модель." }
            val image = if (Build.VERSION.SDK_INT >= 28) {
                ImageDecoder.decodeBitmap(ImageDecoder.createSource(contentResolver, uri)) {
                    decoder, _, _ -> decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                }
            } else {
                @Suppress("DEPRECATION")
                MediaStore.Images.Media.getBitmap(contentResolver, uri)
            }
            val scores = model.classify(image)
            val labels = assets.open("labels.txt").bufferedReader().use { it.readLines() }
            require(labels.size == scores.size)
            val best = scores.indices.sortedByDescending { scores[it] }.take(3)
            status.text = "SHA-256 ${model.hash.take(16)}\n" + best.joinToString("\n") {
                "${labels[it]} — ${scores[it]}"
            }
        }.onFailure { status.text = it.localizedMessage }
    }

    override fun onDestroy() {
        active?.close()
        super.onDestroy()
    }
}

private class LoadedModel(private val interpreter: Interpreter, val hash: String) : AutoCloseable {
    fun classify(image: Bitmap): FloatArray {
        val scaled = Bitmap.createScaledBitmap(image, 224, 224, true)
        val pixels = IntArray(224 * 224)
        scaled.getPixels(pixels, 0, 224, 0, 0, 224, 224)
        val input = ByteBuffer.allocateDirect(224 * 224 * 3 * 4).order(ByteOrder.nativeOrder())
        for (rgb in pixels) {
            input.putFloat(((rgb shr 16) and 255) / 127.5f - 1f)
            input.putFloat(((rgb shr 8) and 255) / 127.5f - 1f)
            input.putFloat((rgb and 255) / 127.5f - 1f)
        }
        input.rewind()
        return Array(1) { FloatArray(1000) }.also { interpreter.run(input, it) }[0]
    }

    override fun close() = interpreter.close()

    companion object {
        fun open(file: File): LoadedModel {
            val hash = MessageDigest.getInstance("SHA-256").digest(file.readBytes())
                .joinToString("") { "%02x".format(it) }
            val engine = Interpreter(file)
            try {
                engine.allocateTensors()
                val input = engine.getInputTensor(0)
                val output = engine.getOutputTensor(0)
                require(input.dataType() == DataType.FLOAT32 &&
                    input.shape().contentEquals(intArrayOf(1, 224, 224, 3)))
                require(output.dataType() == DataType.FLOAT32 &&
                    output.shape().contentEquals(intArrayOf(1, 1000)))
                return LoadedModel(engine, hash)
            } catch (error: Exception) {
                engine.close()
                throw error
            }
        }
    }
}
