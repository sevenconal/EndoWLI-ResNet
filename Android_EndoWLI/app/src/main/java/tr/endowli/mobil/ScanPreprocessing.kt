package tr.endowli.mobil

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.exifinterface.media.ExifInterface
import java.io.IOException
import java.io.InputStream
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round

internal data class LetterboxArea(val left: Int, val top: Int, val width: Int, val height: Int, val size: Int)
internal data class PreparedScan(val letterbox: IntArray, val preview: Bitmap?, val area: LetterboxArea)

internal object ScanPreprocessing {
    private const val PRECISION_BITS = 22
    private const val COEFFICIENT_SCALE = 1 shl PRECISION_BITS
    private const val HALF = COEFFICIENT_SCALE / 2

    fun prepare(open: () -> InputStream, size: Int, preview: Boolean = false): PreparedScan {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        open().use { BitmapFactory.decodeStream(it, null, bounds) }
        val width = bounds.outWidth
        val height = bounds.outHeight
        if (width <= 0 || height <= 0) throw IOException("Görüntü biçimi okunamadı.")
        if (width.toLong() * height > 16_000_000 || max(width, height) > 8192) {
            throw IOException("Görüntü çok büyük. En fazla 16 MP ve 8192 piksel kenar uzunluğu desteklenir.")
        }

        val orientation = open().use {
            try {
                ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, 1)
            } catch (_: IOException) {
                1
            }
        }
        val options = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inPremultiplied = false
            inScaled = false
        }
        val bitmap = open().use { BitmapFactory.decodeStream(it, null, options) }
            ?: throw IOException("Görüntü çözümlenemedi.")
        val raw = try {
            IntArray(width * height).also { bitmap.getPixels(it, 0, width, 0, 0, width, height) }
        } finally {
            bitmap.recycle()
        }
        val image = oriented(raw, width, height, orientation)
        val reduced = fit(image, size)
        val left = (size - reduced.width) / 2
        val top = (size - reduced.height) / 2
        val letterbox = IntArray(size * size)
        for (y in 0 until reduced.height) {
            for (x in 0 until reduced.width) {
                letterbox[(y + top) * size + x + left] = reduced[x, y]
            }
        }

        val display = if (preview) {
            val fitted = fit(image, min(640, max(image.width, image.height)))
            val opaque = IntArray(fitted.width * fitted.height) { index ->
                fitted[index % fitted.width, index / fitted.width] or 0xFF000000.toInt()
            }
            Bitmap.createBitmap(opaque, fitted.width, fitted.height, Bitmap.Config.ARGB_8888)
        } else null
        return PreparedScan(letterbox, display, LetterboxArea(left, top, reduced.width, reduced.height, size))
    }

    private class Pixels(
        val width: Int,
        val height: Int,
        private val rgb: IntArray,
        private val start: Int = 0,
        private val stepX: Int = 1,
        private val stepY: Int = width,
    ) {
        operator fun get(x: Int, y: Int): Int = rgb[start + x * stepX + y * stepY]
    }

    private fun oriented(raw: IntArray, w: Int, h: Int, orientation: Int): Pixels =
        when (orientation) {
            2 -> Pixels(w, h, raw, w - 1, -1, w)
            3 -> Pixels(w, h, raw, w * h - 1, -1, -w)
            4 -> Pixels(w, h, raw, w * (h - 1), 1, -w)
            5 -> Pixels(h, w, raw, 0, w, 1)
            6 -> Pixels(h, w, raw, w * (h - 1), -w, 1)
            7 -> Pixels(h, w, raw, w * h - 1, -w, -1)
            8 -> Pixels(h, w, raw, w - 1, w, -1)
            else -> Pixels(w, h, raw)
        }

    private fun fit(image: Pixels, size: Int): Pixels {
        val scale = min(size.toDouble() / image.width, size.toDouble() / image.height)
        val width = round(image.width * scale).toInt().coerceIn(1, size)
        val height = round(image.height * scale).toInt().coerceIn(1, size)
        val verticalFirst = image.height > height && image.height - height > (image.width - width) * 2
        return if (verticalFirst) resize(resize(image, height, false), width, true)
        else resize(resize(image, width, true), height, false)
    }

    private data class Kernel(val start: Int, val weights: IntArray)

    // Pillow 13's RGB bicubic uses separable, scale-aware kernels and an 8-bit result per pass.
    private fun kernels(source: Int, target: Int): Array<Kernel> {
        val scale = source.toDouble() / target
        val filterScale = max(1.0, scale)
        val support = 2.0 * filterScale
        val inverse = 1.0 / filterScale
        return Array(target) { index ->
            val center = (index + 0.5) * scale
            val first = max(0, (center - support + 0.5).toInt())
            val end = min(source, (center + support + 0.5).toInt())
            val weights = DoubleArray(end - first) { offset ->
                cubic((offset + first - center + 0.5) * inverse)
            }
            val total = weights.sum()
            Kernel(first, IntArray(weights.size) { offset ->
                val weight = weights[offset] / total
                (weight * COEFFICIENT_SCALE + if (weight < 0) -0.5 else 0.5).toInt()
            })
        }
    }

    private fun cubic(distance: Double): Double {
        val x = abs(distance)
        return when {
            x < 1.0 -> (1.5 * x - 2.5) * x * x + 1.0
            x < 2.0 -> (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5
            else -> 0.0
        }
    }

    private fun resize(image: Pixels, target: Int, horizontal: Boolean): Pixels {
        val source = if (horizontal) image.width else image.height
        if (source == target) return image
        val filters = kernels(source, target)
        val width = if (horizontal) target else image.width
        val height = if (horizontal) image.height else target
        val output = IntArray(width * height)
        for (y in 0 until height) {
            for (x in 0 until width) {
                val kernel = filters[if (horizontal) x else y]
                var red = HALF
                var green = HALF
                var blue = HALF
                for (i in kernel.weights.indices) {
                    val position = kernel.start + i
                    val pixel = if (horizontal) image[position, y] else image[x, position]
                    val w = kernel.weights[i]
                    red += ((pixel shr 16) and 255) * w
                    green += ((pixel shr 8) and 255) * w
                    blue += (pixel and 255) * w
                }
                output[y * width + x] = (clip(red) shl 16) or (clip(green) shl 8) or clip(blue)
            }
        }
        return Pixels(width, height, output)
    }

    private fun clip(value: Int): Int = (value shr PRECISION_BITS).coerceIn(0, 255)
}
