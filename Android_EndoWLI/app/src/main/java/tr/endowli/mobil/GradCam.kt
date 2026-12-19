package tr.endowli.mobil

import android.graphics.Bitmap
import kotlin.math.min
import kotlin.math.roundToInt

internal object GradCam {
    fun normalizedCrop(map: Array<FloatArray>, area: LetterboxArea): FloatArray {
        val mapHeight = map.size
        val mapWidth = map.first().size
        val heat = FloatArray(area.width * area.height) { index ->
            val x = index % area.width + area.left
            val y = index / area.width + area.top
            bilinear(x, y, area.size, area.size, mapWidth, mapHeight) { sx, sy -> map[sy][sx] }
        }
        val low = heat.min()
        val span = heat.max() - low
        if (span == 0f) return FloatArray(heat.size)
        for (index in heat.indices) heat[index] = (heat[index] - low) / span
        return heat
    }

    fun overlay(scan: PreparedScan, map: Array<FloatArray>): Bitmap? {
        val photo = scan.preview ?: return null
        val heat = normalizedCrop(map, scan.area)
        if (heat.none { it > 0f }) return null
        val width = photo.width
        val height = photo.height
        val pixels = IntArray(width * height)
        photo.getPixels(pixels, 0, width, 0, 0, width, height)
        for (index in pixels.indices) {
            val value = bilinear(index % width, index / width, width, height, scan.area.width, scan.area.height) {
                sx, sy -> heat[sy * scan.area.width + sx]
            }
            val scaled = value * (PALETTE.lastIndex)
            val segment = scaled.toInt().coerceIn(0, PALETTE.lastIndex - 1)
            val tone = mix(PALETTE[segment], PALETTE[segment + 1], scaled - segment)
            pixels[index] = mix(pixels[index], tone, value * 0.72f)
        }
        return Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
    }

    private inline fun bilinear(
        x: Int, y: Int, outWidth: Int, outHeight: Int, inWidth: Int, inHeight: Int,
        sample: (Int, Int) -> Float,
    ): Float {
        val sx = ((x + 0.5f) * inWidth / outWidth - 0.5f).coerceIn(0f, (inWidth - 1).toFloat())
        val sy = ((y + 0.5f) * inHeight / outHeight - 0.5f).coerceIn(0f, (inHeight - 1).toFloat())
        val x0 = sx.toInt()
        val y0 = sy.toInt()
        val x1 = min(x0 + 1, inWidth - 1)
        val y1 = min(y0 + 1, inHeight - 1)
        val fx = sx - x0
        val fy = sy - y0
        val top = sample(x0, y0) * (1f - fx) + sample(x1, y0) * fx
        val bottom = sample(x0, y1) * (1f - fx) + sample(x1, y1) * fx
        return top * (1f - fy) + bottom * fy
    }

    private fun mix(from: Int, to: Int, fraction: Float): Int {
        fun channel(shift: Int): Int {
            val a = from shr shift and 255
            val b = to shr shift and 255
            return (a + (b - a) * fraction).roundToInt().coerceIn(0, 255) shl shift
        }
        return 0xFF000000.toInt() or channel(16) or channel(8) or channel(0)
    }

    private val PALETTE = intArrayOf(0x2A123D, 0x8F2855, 0xE45935, 0xFFAA39, 0xFFF3AD)
}
