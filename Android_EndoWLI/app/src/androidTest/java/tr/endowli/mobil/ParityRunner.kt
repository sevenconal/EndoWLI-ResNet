package tr.endowli.mobil

import android.app.Activity
import android.app.Instrumentation
import android.os.Bundle
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

/** Exercises the Android decoder, preprocessor, native runtime and softmax on the target device. */
class ParityRunner : Instrumentation() {
    override fun onCreate(arguments: Bundle?) {
        super.onCreate(arguments)
        start()
    }

    override fun onStart() {
        val output = JSONArray()
        val problems = mutableListOf<String>()
        val results = Bundle()
        try {
            val testAssets = context.assets
            Inference(targetContext).use { engine ->
                for (model in ModelSpec.load(targetContext)) {
                    val references = testAssets.open("parity/${model.id}.json").bufferedReader().use {
                        JSONArray(it.readText())
                    }
                    for (index in 0 until references.length()) {
                        val item = references.getJSONObject(index)
                        val asset = item.getString("asset")
                        val referenceBytes = testAssets.open("parity/${item.getString("expected_rgb")}").use {
                            it.readBytes()
                        }
                        val expectedRgb = IntArray(model.size * model.size) { i ->
                            ((referenceBytes[i * 3].toInt() and 255) shl 16) or
                                ((referenceBytes[i * 3 + 1].toInt() and 255) shl 8) or
                                (referenceBytes[i * 3 + 2].toInt() and 255)
                        }
                        val prepared = ScanPreprocessing.prepare(
                            { testAssets.open("parity/$asset") }, model.size,
                        )
                        val actualRgb = prepared.letterbox
                        val pixelDiff = actualRgb.indices.maxOf { i ->
                            maxOf(
                                abs((actualRgb[i] shr 16 and 255) - (expectedRgb[i] shr 16 and 255)),
                                abs((actualRgb[i] shr 8 and 255) - (expectedRgb[i] shr 8 and 255)),
                                abs((actualRgb[i] and 255) - (expectedRgb[i] and 255)),
                            )
                        }
                        val fromImage = engine.predict(model, actualRgb)
                        val fromPythonPixels = if (pixelDiff == 0) fromImage else engine.predict(model, expectedRgb)
                        val pythonScores = item.getJSONArray("python_scores")
                        val pythonLogits = item.getJSONArray("python_logits")
                        fun scoreDiff(prediction: Prediction) =
                            prediction.scores.indices.maxOf { abs(prediction.scores[it] - pythonScores.getDouble(it)) }
                        fun logitDiff(prediction: Prediction) =
                            prediction.logits.indices.maxOf { abs(prediction.logits[it] - pythonLogits.getDouble(it)) }
                        val expectedLabel = item.getString("python_label")
                        val predictedLabel = model.classes[fromImage.topIndex]
                        val imageScoreDiff = scoreDiff(fromImage)
                        val runtimeScoreDiff = scoreDiff(fromPythonPixels)
                        val runtimeLogitDiff = logitDiff(fromPythonPixels)
                        val expectedHeat = testAssets.open("parity/${item.getString("expected_heat")}").use {
                            ByteBuffer.wrap(it.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                        }
                        val actualHeat = GradCam.normalizedCrop(fromImage.heatMap, prepared.area)
                        check(expectedHeat.remaining() == actualHeat.size)
                        val heatDiff = actualHeat.indices.maxOf { abs(actualHeat[it] - expectedHeat.get(it)) }
                        val key = "${model.id}/$asset"
                        if (asset.endsWith(".png") && pixelDiff != 0) problems += "$key RGB delta=$pixelDiff"
                        if (predictedLabel != expectedLabel || imageScoreDiff > 0.01) {
                            problems += "$key Python=$expectedLabel Android=$predictedLabel delta=$imageScoreDiff"
                        }
                        if (model.classes[fromPythonPixels.topIndex] != expectedLabel ||
                            runtimeScoreDiff > 1e-4 || runtimeLogitDiff > 1e-3
                        ) {
                            problems += "$key runtime score delta=$runtimeScoreDiff logit delta=$runtimeLogitDiff"
                        }
                        if (heatDiff > 1e-3f) problems += "$key Grad-CAM delta=$heatDiff"
                        output.put(JSONObject().apply {
                            put("model", model.id)
                            put("classes", JSONArray(model.classes))
                            put("asset", asset)
                            put("image", item.getString("image"))
                            put("true_label", item.getString("true_label"))
                            put("python_label", expectedLabel)
                            put("android_label", predictedLabel)
                            put("max_rgb_diff", pixelDiff)
                            put("different_pixels", actualRgb.indices.count { (actualRgb[it] and 0xFFFFFF) != expectedRgb[it] })
                            put("max_score_diff", imageScoreDiff)
                            put("max_logit_diff", logitDiff(fromImage))
                            put("same_tensor_max_score_diff", runtimeScoreDiff)
                            put("same_tensor_max_logit_diff", runtimeLogitDiff)
                            put("grad_cam_max_diff", heatDiff.toDouble())
                            put("grad_cam_autograd_diff", item.getDouble("grad_cam_autograd_diff"))
                            put("python_scores", pythonScores)
                            put("android_scores", JSONArray(fromImage.scores.toList()))
                        })
                    }
                }
            }
            try {
                ScanPreprocessing.prepare({ ByteArrayInputStream(byteArrayOf(1, 2, 3)) }, 224)
                problems += "Invalid image was accepted."
            } catch (_: IOException) {
                // Invalid formats must fail before inference.
            }
        } catch (failure: Throwable) {
            Log.e("EndoWLIParity", "Parity suite failed", failure)
            problems += Log.getStackTraceString(failure)
        }
        File(targetContext.filesDir, "android-parity.json").writeText(output.toString(2))
        results.putString("stream", "\nAndroid parity: ${output.length()} comparisons, ${problems.size} failures\n" +
            problems.joinToString("\n"))
        finish(if (problems.isEmpty() && output.length() > 0) Activity.RESULT_OK else Activity.RESULT_CANCELED, results)
    }
}
