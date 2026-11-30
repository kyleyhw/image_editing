<script>
  import { onMount } from "svelte";
  import { S, addSample, selectPhoto, removePhoto, photoURL } from "../lib/studio.svelte.js";
  import Showcase from "./Showcase.svelte";
  let samples = $state([]), root = $state();
  // the start screen always opens at its top (Your photos), wherever the page was scrolled before
  onMount(() => { root?.scrollIntoView({ block: "start" }); window.scrollTo(0, 0); });
  onMount(async () => {
    try { samples = await (await fetch(`${import.meta.env.BASE_URL}samples/samples.json`)).json(); } catch { samples = []; }
  });
  const mb = (b) => (b / 1e6).toFixed(1);
</script>

<section class="welcome" bind:this={root}>
  {#if S.photos.length}
    <div class="samples your-photos">
      <div class="side-head"><span>Your photos</span><span class="muted">kept on this device</span></div>
      <div class="sample-grid">
        {#each S.photos as p (p.id)}
          <div class="sample-wrap">
            <button class="sample" onclick={() => selectPhoto(p.id)} disabled={S.busy} title={p.name}>
              <img src={photoURL(p.id, 240)} alt="" loading="lazy" /><span>{p.name}</span>
            </button>
            {#if S.caps.persist}<button class="sample-x" title="Remove this photo" aria-label={`Remove ${p.name}`} onclick={() => removePhoto(p.id)}>✕</button>{/if}
          </div>
        {/each}
      </div>
    </div>
  {/if}
  <div class="welcome-main panel">
    <div class="welcome-text">
      <h1>A photo editor that fits looks to your photo</h1>
      <p>Choose a look (film stocks, golden hour, moody portraits, night city) and its sliders are set for what is in
        your frame. Every slider stays editable, from white balance and curves to masks for sky and people,
        lens blur and tilt-shift. Opens camera raw files; exports JPEG, 16-bit PNG or TIFF, a Lightroom preset or a LUT.</p>
      {#if S.backend === "browser"}<p class="muted">Everything runs in this browser; your photos are not uploaded anywhere.</p>{/if}
      <div class="cta">
        <label for="upload" class="btn primary">Choose a photo…</label>
        <span class="muted">or drop one here</span>
      </div>
      {#if S.backend === "browser" && !S.model.ready}
        <div class="model">
          {#if S.model.error}<span>Couldn't load the model: {S.model.error}</span>
          {:else}
            <span>Loading model{S.model.total ? ` · ${mb(S.model.loaded)} of ${mb(S.model.total)} MB` : "…"}</span>
            <span class="bar"><span style={`width:${S.model.total ? (100 * S.model.loaded) / S.model.total : 5}%`}></span></span>
          {/if}
        </div>
      {/if}
    </div>
    <Showcase />
  </div>

  {#if samples.length}
    <div class="samples">
      <div class="side-head"><span>Try a sample</span><span class="muted">unedited camera pictures, CC0, via raw.pixls.us</span></div>
      <div class="sample-grid">
        {#each samples as s}
          <button class="sample" onclick={() => addSample(s)} disabled={S.busy} title={s.attribution ?? s.title}>
            <img src={`${import.meta.env.BASE_URL}samples/${s.thumb}`} alt="" loading="lazy" />
            <span>{s.name ?? s.title}</span>{#if s.hint}<small>Try: {s.hint}</small>{/if}
          </button>
        {/each}
      </div>
    </div>
  {/if}
</section>
