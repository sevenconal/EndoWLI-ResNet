package tr.endowli.mobil

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp

internal data class ModelSpec(
    val id: String,
    val name: String,
    val classes: List<String>,
    val size: Int,
    val mean: FloatArray,
    val std: FloatArray,
    val file: String,
    val sha256: String,
) {
    companion object {
        fun load(context: Context): List<ModelSpec> {
            val assets = context.assets
            val names = assets.list("models").orEmpty()
            return listOf("resnet34", "resnet18", "resnet50")
                .filter { "$it.json" in names }
                .map { id ->
                    val json = assets.open("models/$id.json").bufferedReader().use {
                        JSONObject(it.readText())
                    }
                    val classes = json.getJSONArray("classes")
                    fun vector(key: String) = FloatArray(3) {
                        json.getJSONArray(key).getDouble(it).toFloat()
                    }
                    require(json.getInt("image_size") == 224 && json.getString("interpolation") == "bicubic")
                    require(classes.length() == 4)
                    ModelSpec(
                        id, json.getString("name"), List(classes.length(), classes::getString),
                        json.getInt("image_size"), vector("mean"), vector("std"),
                        json.getString("onnx_file"), json.getString("onnx_sha256"),
                    )
                }.also { require(it.firstOrNull()?.id == "resnet34") }
        }
    }
}

internal data class Prediction(val logits: FloatArray, val scores: DoubleArray, val heatMap: Array<FloatArray>) {
    val topIndex: Int get() = scores.indices.maxBy { scores[it] }
}

internal class Inference(private val context: Context) : AutoCloseable {
    private val environment by lazy { OrtEnvironment.getEnvironment() }
    private var session: OrtSession? = null
    private var activeModel: String? = null

    fun predict(spec: ModelSpec, rgb: IntArray): Prediction {
        val runner = sessionFor(spec)
        val plane = spec.size * spec.size
        require(rgb.size == plane)
        val input = ByteBuffer.allocateDirect(3 * plane * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder()).asFloatBuffer()
        for (channel in 0..2) {
            val shift = 16 - channel * 8
            for (pixel in rgb) {
                val value = ((pixel shr shift) and 255) / 255f
                input.put((value - spec.mean[channel]) / spec.std[channel])
            }
        }
        input.rewind()
        val size = spec.size.toLong()
        return OnnxTensor.createTensor(environment, input, longArrayOf(1, 3, size, size)).use { tensor ->
            runner.run(mapOf("image" to tensor)).use { output ->
                @Suppress("UNCHECKED_CAST")
                val logits = (output[0].value as Array<FloatArray>).single()
                require(logits.size == spec.classes.size && logits.all(Float::isFinite))
                val max = logits.max().toDouble()
                val exponents = DoubleArray(logits.size) { exp(logits[it].toDouble() - max) }
                val total = exponents.sum()
                val scores = DoubleArray(exponents.size) { exponents[it] / total }
                val top = logits.indices.maxBy { logits[it] }
                @Suppress("UNCHECKED_CAST")
                val cam = (output[1].value as Array<Array<Array<FloatArray>>>).single()[top]
                Prediction(logits, scores, cam)
            }
        }
    }

    private fun sessionFor(spec: ModelSpec): OrtSession {
        session?.let { if (activeModel == spec.id) return it }
        close()
        val directory = File(context.codeCacheDir, "models")
        directory.mkdirs()
        val target = File(directory, "${spec.id}-${spec.sha256.take(16)}.onnx")
        if (!target.isFile) {
            val temporary = File.createTempFile(spec.id, ".tmp", directory)
            try {
                context.assets.open("models/${spec.file}").use { source ->
                    temporary.outputStream().use { source.copyTo(it, bufferSize = 64 * 1024) }
                }
                check(temporary.renameTo(target))
            } finally {
                temporary.delete()
            }
        }
        return OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(1, 4))
            options.setInterOpNumThreads(1)
            environment.createSession(target.absolutePath, options)
        }.also {
            session = it
            activeModel = spec.id
        }
    }

    override fun close() {
        session?.close()
        session = null
        activeModel = null
    }
}
