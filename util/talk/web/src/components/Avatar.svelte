<script>
  import { avatarURL } from '../lib/avatars.js';

  export let value = '';
  export let fallback = 'spark';
  export let alt = '';
  export let crop = null;
  export let onratio = () => {};
  let ratio = 1;
  // Leave the four corners inside the rounded profile mask in fit mode.
  $: fit = crop?.fit;
  $: zoom = fit ? 0.8 / Math.max(ratio, 1 / ratio) : (crop?.zoom || 1);
  $: width = Math.max(1, ratio) * zoom;
  $: height = Math.max(1, 1 / ratio) * zoom;
  function loaded(event) {
    const img = event.currentTarget;
    ratio = img.naturalWidth / img.naturalHeight;
    onratio(ratio);
  }
</script>

<span class="avatar-frame">
  <img class="avatar-picture" src={avatarURL(value, fallback)} {alt} draggable="false" onload={loaded}
    style:width={width * 100 + '%'} style:height={height * 100 + '%'}
    style:left={(1 - width) * (fit ? 0.5 : crop?.x ?? 0.5) * 100 + '%'}
    style:top={(1 - height) * (fit ? 0.5 : crop?.y ?? 0.5) * 100 + '%'} />
</span>

<style>
  .avatar-frame { display:block; position:relative; overflow:hidden; width:100%; height:100%; border-radius:inherit; }
  .avatar-frame img { position:absolute; max-width:none; max-height:none; user-select:none; pointer-events:none; }
</style>
