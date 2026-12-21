# Warm Cinematic Documentary 3D Style Guide (`claude-blender`)

## Core Look
Calm, atmospheric 3D documentary visuals inspired by modern high-contrast explainer documentaries, adapted with a warm signature palette:

1. **Lighting:**
   - **Key light:** Low-angle directional sun (`12°-22°` elevation) in warm coral/amber (`#D97757` to `#F49A6E`), throwing crisp raking shadows across terrain and bevels.
   - **Rim / Highlight:** Soft cream/ivory rim light (`#FFF1DE`) separating silhouettes from deep shadows.
   - **Fill / Shadows:** Deep blue-black ambient/world (`#080C18`) and subtle cool slate bounce so dark areas feel cinematic and deep, never muddy gray or pure flat black.
   - **Practical accents:** Glowing amber/red instrument warning lights, warm engine exhaust plumes, and crisp cyan/white status indicators.
2. **Atmosphere & Bloom:**
   - Subtle compositor `FOG_GLOW` bloom (threshold `1.1`, mix `-0.65`) around emissive thrusters, beacons, and specular edges.
   - Light localized haze/dust plumes near the ground — keep global volume density low (`<= 0.003`) so distant subjects stay sharp and readable in 1 second.
3. **Geometry & Materials:**
   - Clean, deliberate mid-poly geometry with beveled edges (`Bevel` modifier) so highlights catch every seam.
   - Distinct material contrast: crinkled gold thermal foil (`Metallic 0.92, Roughness 0.28` with procedural bump), matte ceramic/painted hull (`Roughness 0.55`), dark carbon/titanium struts (`Metallic 0.8, Roughness 0.38`), and dusty matte regolith (`Roughness 0.92`).
   - Zero human faces, zero copyrighted logos, zero real mission insignia.
4. **Camera:**
   - Slow, confident documentary moves: wide establishing push-ins, steady orbital tracking, dramatic low-angle boulder-field sweeps, and a calm crane/close-up for the climax.
   - Focal lengths between `28 mm` (wide terrain scale) and `55 mm` (cinematic telemetry/hero close-up).
5. **Readability Rule:**
   - Every frame must read clearly in under 1 second at phone/thumbnail size. Keep the hero subject brightly lit against darker negative space.
