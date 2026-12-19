package tr.endowli.mobil

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.net.Uri
import android.os.Bundle
import android.util.Log
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import java.io.IOException
import java.text.NumberFormat
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.roundToInt

class MainActivity : Activity() {
    private val paper = Color.rgb(242, 246, 244)
    private val ink = Color.rgb(22, 43, 39)
    private val muted = Color.rgb(73, 100, 93)
    private val teal = Color.rgb(16, 110, 98)
    private val pale = Color.rgb(229, 242, 235)
    private val border = Color.rgb(220, 232, 226)
    private val labels = mapOf(
        "EGC" to "Erken mide kanseri",
        "HGIN" to "Yüksek dereceli intraepitelyal neoplazi",
        "IM&CG" to "İntestinal metaplazi ve kronik gastrit",
        "LGIN" to "Düşük dereceli intraepitelyal neoplazi",
    )
    private val percentage = NumberFormat.getPercentInstance(Locale.forLanguageTag("tr-TR")).apply {
        minimumFractionDigits = 1
        maximumFractionDigits = 1
    }
    private val worker = Executors.newSingleThreadExecutor()
    private lateinit var inference: Inference
    private var models = emptyList<ModelSpec>()
    private var selected = 0
    private var scan: PreparedScan? = null
    private var uri: Uri? = null
    private var busy = false
    private var pendingRestore: DoubleArray? = null
    private var lastScores: DoubleArray? = null

    private lateinit var scroll: ScrollView
    private lateinit var selectModel: Button
    private lateinit var chooseImage: Button
    private lateinit var analyze: Button
    private lateinit var preview: ImageView
    private lateinit var emptyPreview: LinearLayout
    private lateinit var progress: LinearLayout
    private lateinit var progressText: TextView
    private lateinit var error: TextView
    private lateinit var results: LinearLayout

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        inference = Inference(applicationContext)
        models = try {
            ModelSpec.load(this)
        } catch (failure: Exception) {
            Log.e(TAG, "Model catalog", failure)
            emptyList()
        }
        selected = models.indexOfFirst { it.id == state?.getString("model") }.coerceAtLeast(0)
        createInterface()
        if (models.isEmpty()) {
            showError("Model dosyaları açılamadı. APK’yı yeniden kurmayı deneyin.")
        } else {
            state?.getString("uri")?.let {
                pendingRestore = state.getDoubleArray("scores")
                openImage(Uri.parse(it))
            }
        }
    }

    override fun onSaveInstanceState(state: Bundle) {
        super.onSaveInstanceState(state)
        models.getOrNull(selected)?.let { state.putString("model", it.id) }
        uri?.let { state.putString("uri", it.toString()) }
        state.putDoubleArray("scores", lastScores)
    }

    override fun onDestroy() {
        worker.execute { inference.close() }
        worker.shutdown()
        super.onDestroy()
    }

    private fun createInterface() {
        scroll = ScrollView(this).apply {
            isFillViewport = true
            clipToPadding = false
            setBackgroundColor(paper)
        }
        val page = column(20).apply { setPadding(dp(20), dp(16), dp(20), dp(30)) }
        scroll.addView(page, FrameLayout.LayoutParams(-1, -2))
        setContentView(scroll)

        val header = row().apply { gravity = Gravity.CENTER_VERTICAL }
        val logo = ImageView(this).apply {
            setImageResource(R.drawable.ic_endowli)
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
        }
        header.addView(logo, LinearLayout.LayoutParams(dp(42), dp(42)).apply { marginEnd = dp(12) })
        header.addView(column().apply {
            addView(text("EndoWLI-NBI", 26, bold = true))
            addView(text("Mobil Analiz", 15, muted))
        })
        page.append(header, 0)

        val modelCard = column(10).apply { background = shape(Color.WHITE, 18, border) }
        val modelLine = row().apply { gravity = Gravity.CENTER_VERTICAL }
        modelLine.addView(text("Model", 14, muted, true).apply {
            setPadding(dp(5), 0, dp(8), 0)
        })
        selectModel = action("", teal, pale).apply {
            setOnClickListener { showModelPicker() }
        }
        modelLine.addView(selectModel, LinearLayout.LayoutParams(0, dp(48), 1f))
        modelCard.addView(modelLine)
        page.append(modelCard, 20)

        val imageCard = column(14).apply { background = shape(Color.WHITE, 22, border) }
        imageCard.append(text("Endoskopi görüntüsü", 18, bold = true), 0)
        val viewer = FrameLayout(this).apply {
            background = shape(pale, 14)
            clipToOutline = true
        }
        preview = ImageView(this).apply {
            scaleType = ImageView.ScaleType.FIT_CENTER
            setBackgroundColor(Color.rgb(17, 36, 32))
            visibility = View.GONE
            contentDescription = "Seçilen endoskopi görüntüsü"
        }
        viewer.addView(preview, FrameLayout.LayoutParams(-1, -1))
        emptyPreview = column(16).apply {
            gravity = Gravity.CENTER
            addView(text("Görüntü seçilmedi", 15, muted, true))
            append(text("Analiz için galeriden bir görüntü seçin.", 13, muted).apply {
                gravity = Gravity.CENTER
            }, 4)
        }
        viewer.addView(emptyPreview, FrameLayout.LayoutParams(-1, -1))
        imageCard.addView(viewer, LinearLayout.LayoutParams(-1, dp(194)).apply { topMargin = dp(12) })

        val actions = row()
        chooseImage = action("Galeriden seç", teal, pale).apply {
            setOnClickListener { pickImage() }
        }
        analyze = action("Analiz et", Color.WHITE, teal).apply {
            setOnClickListener { analyzeScan() }
        }
        actions.addView(chooseImage, LinearLayout.LayoutParams(0, dp(50), 1f).apply { marginEnd = dp(8) })
        actions.addView(analyze, LinearLayout.LayoutParams(0, dp(50), 1f))
        imageCard.append(actions, 12)

        progress = row().apply {
            gravity = Gravity.CENTER_VERTICAL
            visibility = View.GONE
            accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
            addView(ProgressBar(this@MainActivity).apply {
                isIndeterminate = true
                indeterminateTintList = ColorStateList.valueOf(teal)
            }, LinearLayout.LayoutParams(dp(22), dp(22)).apply { marginEnd = dp(10) })
        }
        progressText = text("", 14, muted)
        progress.addView(progressText)
        imageCard.append(progress, 12)
        error = text("", 14, Color.rgb(143, 49, 39), true).apply {
            visibility = View.GONE
            accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_ASSERTIVE
        }
        imageCard.append(error, 10)
        page.append(imageCard, 12)

        results = column(16).apply {
            background = shape(Color.WHITE, 22, border)
            visibility = View.GONE
            accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
        }
        page.append(results, 12)
        val note = text("Araştırma amaçlı model çıktısıdır. Klinik tanı aracı değildir.", 13, muted).apply {
            background = shape(pale, 14)
            setPadding(dp(14), dp(13), dp(14), dp(13))
        }
        page.append(note, 12)
        updateControls()
    }

    private fun showModelPicker() {
        if (models.size < 2) return
        val display = models.map { "${it.name}  ·  ${it.size} × ${it.size}" }
        AlertDialog.Builder(this)
            .setTitle("Model seç")
            .setSingleChoiceItems(display.toTypedArray(), selected) { dialog, position ->
                if (position != selected) {
                    selected = position
                    clearResults()
                    hideError()
                    updateControls()
                }
                dialog.dismiss()
            }
            .setNegativeButton("İptal", null)
            .show()
    }

    private fun updateControls() {
        selectModel.text = models.getOrNull(selected)?.let {
            "${it.name}  ·  ${it.size} × ${it.size}" + if (models.size > 1) "  ▾" else ""
        } ?: "Model bulunamadı"
        selectModel.isEnabled = !busy && models.size > 1
        chooseImage.isEnabled = !busy && models.isNotEmpty()
        analyze.isEnabled = !busy && scan != null && models.isNotEmpty()
    }

    private fun setBusy(message: String?) {
        busy = message != null
        progressText.text = message.orEmpty()
        progress.visibility = if (busy) View.VISIBLE else View.GONE
        updateControls()
    }

    private fun pickImage() {
        val picker = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "image/*"
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION)
        }
        try {
            @Suppress("DEPRECATION")
            startActivityForResult(picker, PICK_IMAGE)
        } catch (failure: android.content.ActivityNotFoundException) {
            showError("Bu cihazda görüntü seçici bulunamadı.")
        }
    }

    @Deprecated("Handles the platform document picker result")
    override fun onActivityResult(request: Int, result: Int, data: Intent?) {
        super.onActivityResult(request, result, data)
        if (request != PICK_IMAGE || result != RESULT_OK) return
        val image = data?.data ?: return
        openImage(image)
    }

    private fun openImage(image: Uri) {
        val size = models[selected].size
        hideError()
        setBusy("Görüntü hazırlanıyor…")
        submit(
            fallback = "Görüntü açılamadı. Cihazda kayıtlı başka bir görüntü seçin.",
            action = {
                ScanPreprocessing.prepare(
                    { contentResolver.openInputStream(image) ?: throw IOException("Dosya açılamadı.") },
                    size,
                    preview = true,
                )
            },
            onFailure = { pendingRestore = null },
        ) { prepared ->
            rememberImageAccess(image)
            uri = image
            scan = prepared
            preview.setImageBitmap(prepared.preview)
            preview.visibility = View.VISIBLE
            emptyPreview.visibility = View.GONE
            clearResults()
            pendingRestore?.let { if (it.size == 4) showResults(it, moveToResults = false) }
            pendingRestore = null
        }
    }

    private fun rememberImageAccess(image: Uri) {
        try {
            contentResolver.takePersistableUriPermission(image, Intent.FLAG_GRANT_READ_URI_PERMISSION)
        } catch (_: SecurityException) {
            // Some providers only grant access for the active activity.
        }
        uri?.takeIf { it != image }?.let {
            try {
                contentResolver.releasePersistableUriPermission(it, Intent.FLAG_GRANT_READ_URI_PERMISSION)
            } catch (_: SecurityException) {
                // There was no persisted grant for the previous image.
            }
        }
    }

    private fun analyzeScan() {
        val prepared = scan ?: return
        val model = models[selected]
        clearResults()
        hideError()
        setBusy("${model.name} görüntüyü analiz ediyor…")
        submit(
            fallback = "Analiz tamamlanamadı. Tekrar deneyin veya başka bir görüntü seçin.",
            action = {
                val prediction = inference.predict(model, prepared.letterbox)
                prediction.scores to GradCam.overlay(prepared, prediction.heatMap)
            },
        ) { (scores, overlay) -> showResults(scores, moveToResults = true, overlay = overlay) }
    }

    private fun showResults(scores: DoubleArray, moveToResults: Boolean, overlay: Bitmap? = null) {
        val model = models[selected]
        val top = scores.indices.maxBy { scores[it] }
        val code = model.classes[top]
        lastScores = scores
        results.removeAllViews()
        val highlight = column(13).apply {
            background = shape(pale, 14)
            addView(text("Model tahmini", 13, teal, true))
            val summary = row().apply { gravity = Gravity.CENTER_VERTICAL }
            summary.addView(text(code, 27, bold = true), LinearLayout.LayoutParams(0, -2, 1f))
            summary.addView(text(percentage.format(scores[top]), 25, teal, true))
            append(summary, 3)
            append(text(labels.getValue(code), 14, muted), 2)
        }
        results.append(highlight, 0)
        if (overlay != null) {
            val gradCam = action("Grad-CAM göster", teal, pale).apply {
                setOnClickListener { showOverlay(code, overlay) }
            }
            results.addView(gradCam, LinearLayout.LayoutParams(-1, dp(48)).apply { topMargin = dp(10) })
        }
        results.append(text("Sınıf skorları", 17, bold = true), 16)
        model.classes.forEachIndexed { index, name ->
            val line = row().apply { gravity = Gravity.CENTER_VERTICAL }
            val description = "$name · ${labels.getValue(name)}"
            val value = percentage.format(scores[index])
            line.addView(text(description, 13, bold = true), LinearLayout.LayoutParams(0, -2, 1f))
            line.addView(text(value, 13, teal, true).apply { setPadding(dp(8), 0, 0, 0) })
            results.append(line, 11)
            val bar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
                max = 10_000
                progress = (scores[index] * max).roundToInt()
                progressTintList = ColorStateList.valueOf(if (index == top) teal else Color.rgb(84, 147, 134))
                progressBackgroundTintList = ColorStateList.valueOf(pale)
                importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
            }
            results.addView(bar, LinearLayout.LayoutParams(-1, dp(8)).apply { topMargin = dp(4) })
        }
        results.visibility = View.VISIBLE
        if (moveToResults) {
            results.post { scroll.smoothScrollTo(0, results.top - dp(10)) }
        }
    }

    private fun showOverlay(code: String, overlay: Bitmap) {
        val image = ImageView(this).apply {
            setImageBitmap(overlay)
            scaleType = ImageView.ScaleType.FIT_CENTER
            adjustViewBounds = true
            maxHeight = dp(420)
            contentDescription = "$code tahmini için Grad-CAM ısı haritası"
        }
        AlertDialog.Builder(this)
            .setTitle("Grad-CAM · $code")
            .setView(image)
            .setPositiveButton("Kapat", null)
            .show()
    }

    private fun clearResults() {
        lastScores = null
        results.visibility = View.GONE
        results.removeAllViews()
    }

    private fun showError(message: String) {
        error.text = message
        error.visibility = View.VISIBLE
    }

    private fun hideError() {
        error.visibility = View.GONE
    }

    private fun <T> submit(
        fallback: String,
        action: () -> T,
        onFailure: () -> Unit = {},
        onSuccess: (T) -> Unit,
    ) {
        worker.execute {
            val result = try {
                Result.success(action())
            } catch (failure: Exception) {
                Result.failure(failure)
            } catch (failure: OutOfMemoryError) {
                Result.failure(failure)
            }
            runOnUiThread {
                if (isDestroyed || isFinishing) return@runOnUiThread
                result.onSuccess(onSuccess).onFailure { failure ->
                    Log.w(TAG, "Local operation failed", failure)
                    val message = when (failure) {
                        is OutOfMemoryError -> "Cihaz belleği yetersiz. Daha küçük bir görüntüyle tekrar deneyin."
                        is IOException -> failure.message?.takeIf { it.startsWith("Görüntü") } ?: fallback
                        else -> fallback
                    }
                    onFailure()
                    showError(message)
                }
                setBusy(null)
            }
        }
    }

    private fun dp(value: Int): Int = (resources.displayMetrics.density * value).roundToInt()
    private fun row() = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
    private fun column(padding: Int = 0) = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(dp(padding), dp(padding), dp(padding), dp(padding))
    }

    private fun LinearLayout.append(view: View, top: Int) {
        addView(view, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(top) })
    }

    private fun text(copy: String, size: Int, color: Int = ink, bold: Boolean = false) =
        TextView(this).apply {
            text = copy
            textSize = size.toFloat()
            setTextColor(color)
            if (bold) typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        }

    private fun action(title: String, color: Int, fill: Int) = Button(this).apply {
        isAllCaps = false
        textSize = 14f
        text = title
        minHeight = 0
        minimumHeight = 0
        setPadding(dp(8), 0, dp(8), 0)
        stateListAnimator = null
        val states = arrayOf(intArrayOf(-android.R.attr.state_enabled), intArrayOf())
        setTextColor(ColorStateList(states, intArrayOf(muted, color)))
        background = RippleDrawable(
            ColorStateList.valueOf(Color.argb(40, 101, 158, 140)), shape(fill, 12), null,
        )
        backgroundTintList = ColorStateList(states, intArrayOf(pale, fill))
    }

    private fun shape(fill: Int, corner: Int, stroke: Int? = null) = GradientDrawable().apply {
        setColor(fill)
        cornerRadius = dp(corner).toFloat()
        stroke?.let { setStroke(dp(1), it) }
    }

    private companion object {
        const val TAG = "EndoWLI"
        const val PICK_IMAGE = 41
    }
}
