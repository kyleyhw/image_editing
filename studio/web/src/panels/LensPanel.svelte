<script>
  // Lens (Phase 24, A7): depth of field from an estimated depth map, as a wide aperture, a longer lens
  // used from farther away (Telephoto, Compression) or a tilted lens (Tilt); and the depth-free
  // tilt-shift band. The depth model (27 MB) is downloaded only when asked for.
  import { S, slider, setSlider, commit, estimateDepth, lensPreset } from "../lib/studio.svelte.js";
  import Sliders from "./Sliders.svelte";
  const band = $derived(slider("lens_mode") > 0.5);
  const setMode = (b) => { setSlider("lens_mode", b ? 1 : 0); if (b && !slider("lens_amount")) setSlider("lens_amount", 60); commit(); };
</script>

<div class="lens-mode" role="group" aria-label="Lens mode">
  <button class="seg" class:on={!band} disabled={!S.id} onclick={() => setMode(false)}>By depth</button>
  <button class="seg" class:on={band} disabled={!S.id} onclick={() => setMode(true)}>Band</button>
</div>

{#if band}
  <p class="hint">Tilt-shift band: a straight band through the focus point stays sharp and the blur grows with distance
    from it. Needs no depth.</p>
  <Sliders names={["lens_amount", "lens_width", "lens_angle"]} labels={{ lens_amount: "Blur" }} />
  <button class="link-btn" class:on={S.tool === "focus"} disabled={!S.id} onclick={() => (S.tool = S.tool === "focus" ? null : "focus")}>Place the band on the photo</button>
{:else if !S.caps.depth}
  <p class="hint">Blur by depth needs the depth model, which runs in the hosted (browser) version. The band works anywhere.</p>
{:else if !S.depth.ready}
  <p class="hint">Blurs by estimated distance, as a wide aperture, a long lens from far away, or a tilted lens would. The
    depth model (Depth Anything V2, 27 MB) is downloaded once and runs on your device.</p>
  <button class="btn" disabled={!S.id || S.depth.loading} onclick={estimateDepth}>
    {S.depth.loading ? `Estimating depth… ${Math.round(S.depth.progress * 100)} %` : "Estimate depth"}</button>
  {#if S.depth.error}<p class="note">{S.depth.error}</p>{/if}
{:else}
  <div class="row-between">
    <button class="link-btn" onclick={() => lensPreset("telephoto")}>Telephoto portrait</button>
    <button class="link-btn" onclick={() => lensPreset("miniature")}>Miniature</button>
  </div>
  <Sliders names={["lens_amount", "lens_focus", "lens_range", "lens_tele", "lens_tilt", "lens_compress"]} />
  <div class="row-between">
    <button class="link-btn" class:on={S.tool === "focus"} onclick={() => (S.tool = S.tool === "focus" ? null : "focus")}>Pick focus on the photo</button>
    <label class="toggle small"><input type="checkbox" bind:checked={S.depth.show} /> Show depth</label>
  </div>
  <p class="hint">Telephoto: as a lens up to 6× longer from 6× farther away (the blur near the focus stays, the far
    background melts). Tilt: below zero the plane of focus tilts against the scene for the miniature look; above zero it
    lies along the scene. Compression enlarges the background up to 1.3×; the background next to the subject is
    invented, so it suits plain backgrounds. Depth view: brighter is nearer; green is in focus.</p>
{/if}

<style>
  .lens-mode { display: flex; gap: 2px; padding: 3px; margin-bottom: 8px; border-radius: var(--r); border: 1px solid var(--line); width: fit-content; }
</style>
