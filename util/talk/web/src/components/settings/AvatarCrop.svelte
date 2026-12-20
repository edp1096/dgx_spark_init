<script>
  import Avatar from '../Avatar.svelte';
  export let value;
  export let crop;
  export let onchange;
  let ratio = 1;
  let drag;
  const clamp = v => Math.min(1, Math.max(0, v));
  function start(e) {
    if (!e.isPrimary || e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY, crop };
  }
  function move(e) {
    if (drag?.id !== e.pointerId) return;
    const size = e.currentTarget.clientWidth;
    const dx = size * (Math.max(1, ratio) * crop.zoom - 1);
    const dy = size * (Math.max(1, 1 / ratio) * crop.zoom - 1);
    onchange({ ...crop, x: dx ? clamp(drag.crop.x - (e.clientX - drag.x) / dx) : 0.5,
      y: dy ? clamp(drag.crop.y - (e.clientY - drag.y) / dy) : 0.5 });
  }
  function keys(e) {
    const step = e.shiftKey ? 0.1 : 0.02;
    const delta = { ArrowLeft: [step,0], ArrowRight: [-step,0], ArrowUp: [0,step], ArrowDown: [0,-step] }[e.key];
    if (!delta) return;
    e.preventDefault();
    onchange({ ...crop, x: clamp(crop.x + delta[0]), y: clamp(crop.y + delta[1]) });
  }
</script>

<div class="crop">
  <div class="modes">
    <button type="button" aria-pressed={!crop.fit} onclick={() => onchange({ ...crop, fit: false })}>영역 선택</button>
    <button type="button" aria-pressed={!!crop.fit} onclick={() => onchange({ ...crop, fit: true })}>전체 맞춤</button>
  </div>
  {#if crop.fit}
    <div class="stage"><Avatar {value} {crop} alt="전체 맞춤 미리보기" /></div>
    <small>사진 전체가 보이도록 여백을 둡니다.</small>
  {:else}
  <button type="button" class="stage" aria-label="사진 위치 조절" aria-keyshortcuts="ArrowUp ArrowDown ArrowLeft ArrowRight"
    onpointerdown={start} onpointermove={move} onlostpointercapture={() => drag = null} onkeydown={keys}>
    <Avatar {value} {crop} onratio={v => ratio = v} alt="표시 영역 미리보기" />
  </button>
  <small>사진을 끌거나 방향키로 위치를 조절하세요.</small>
  <div class="zoom"><span>확대</span>
    <input type="range" aria-label="사진 확대" min="1" max="6" step="0.05" value={crop.zoom}
    oninput={e => onchange({ ...crop, zoom: e.currentTarget.valueAsNumber })} />
    <output>{Math.round(crop.zoom * 100)}%</output>
  </div>
  <button type="button" onclick={() => onchange({ zoom: 1, x: 0.5, y: 0.5 })}>위치와 확대 초기화</button>
  {/if}
</div>

<style>
  .crop {display:grid; gap:10px; justify-items:center; padding:14px 8px; background:#8596ba12; border-radius:12px; min-width:0}
  .modes {display:flex;gap:6px}
  .crop .modes button[aria-pressed="true"] {border-color:#698dfb;background:#698dfb29}
  .crop .stage {padding:0; border:none; width:min(100%,240px,40dvh); aspect-ratio:1; border-radius:32%; touch-action:none; cursor:grab; box-shadow:0 0 0 1px #8794ac88; position:relative}
  .crop div.stage {cursor:default;touch-action:auto;background:#8596ba22}
  .stage:active {cursor:grabbing}
  .stage:focus-visible {outline:2px solid #698dfb;outline-offset:3px}
  .zoom {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr) 44px;
    align-items: center;
    gap: 10px;
    width: min(100%, 380px);
    font-size: 13px;
  }
  .crop .zoom input[type="range"] {
    box-sizing: border-box;
    width: 100%;
    min-width: 0;
    height: 40px;
    padding: 0;
    margin: 0;
    border: 0;
    background: transparent;
    accent-color: #698dfb;
    cursor: pointer;
    touch-action: pan-y;
  }
  .zoom input:focus-visible { outline: 2px solid #698dfb; outline-offset: 2px; }
  output {min-width:42px;text-align:right;font-variant-numeric:tabular-nums}
  .crop button {font-size:12px; color:inherit; background:transparent; border:1px solid #8596ba66; border-radius:8px; padding:6px 10px}
</style>
