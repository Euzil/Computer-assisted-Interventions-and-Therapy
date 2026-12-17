// These are display thresholds for simulated transmission, not detection probabilities.
export function ctWeight(transmission, mix) {
  const t = Math.max(0, Math.min(1, (transmission / 255 - .25) / .75))
  return mix * t * t * (3 - 2 * t)
}

export function visibleLabel(label, transmission, mix) {
  return mix > 0 && transmission >= 192 ? label : 0
}

export function compose(pixels, fan, mix, images) {
  const fusedLabels = new Uint8Array(fan.length)
  const [ultrasound, ct, fusion] = images.map(image => image.data)
  for (let p = 0; p < fan.length; p++) {
    const j = 4 * p
    const u = pixels[j], c = pixels[j+1], t = pixels[j+3]
    const weight = fan[p] ? ctWeight(t, mix) : 0
    ultrasound[j] = ultrasound[j+1] = ultrasound[j+2] = u
    ct[j] = ct[j+1] = ct[j+2] = c
    fusion[j] = fusion[j+1] = fusion[j+2] = u + (c - u) * weight
    ct[j+3] = 255
    ultrasound[j+3] = fusion[j+3] = fan[p] ? 255 : 0
    if (fan[p]) fusedLabels[p] = visibleLabel(pixels[j+2], t, mix)
  }
  return fusedLabels
}
