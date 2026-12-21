# Adapted shared-frame handling from Imagination Studio chain.py (Apache-2.0).
"""Assemble independent shots against measured scene lengths, in 24 fps frames."""
import base64
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

FPS = 24
# A small speed adjustment absorbs sub-second differences between spoken beats
# and the available footage. Longer gaps get new material.
MAX_STRETCH = 1.10
STILL_FRAMES = 5 * FPS


def _video_frames(path):
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=duration,nb_frames,avg_frame_rate", "-of", "json", str(path)], timeout=25))["streams"][0]
    duration = info.get("duration")
    if duration in (None, "N/A"):
        num, den = map(int, info["avg_frame_rate"].split("/"))
        duration = int(info["nb_frames"]) * den / num
    return max(1, round(float(duration) * FPS))


def _digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _local(folder, filename):
    path = (folder / filename).resolve()
    if not path.is_relative_to(folder.resolve()) or not path.is_file():
        raise ValueError("장면 원본 소재를 찾을 수 없습니다")
    return path


def source_for_reuse(parent, index, old, expected, voice_only):
    # Older timing files referenced a loop render. Only the original asset
    # recorded in its receipt is suitable as a source for a new edit.
    receipt = parent / f"asset-{index}.json"
    record = json.loads(receipt.read_text()) if receipt.is_file() else {}
    if old.get("cuts") and (voice_only or record.get("fixed_edit")):
        return _local(parent, old["asset"]), {"kind":"video", "fixed_edit":True, "cuts":old["cuts"]}
    if old.get("repeated_clip") and not record.get("asset"):
        raise ValueError("이전 영상의 반복 없는 원본 클립이 필요합니다")
    if record.get("kind", old.get("kind")) != expected:
        raise ValueError("원본 장면과 요청한 소재 형식이 다릅니다")
    return _local(parent, record.get("asset") or old["asset"]), {"kind": expected}


def _cut_key(request):
    return hashlib.sha256(json.dumps([request["visual"], request["image_prompt"]], ensure_ascii=False).encode()).hexdigest()


def _additional(folder, parent, request, project, bridge):
    key = _cut_key(request)
    ext = "mp4" if request["visual"] == "video" else "png"
    name = f"cut-{key}.{ext}"
    receipt = Path(name).with_suffix(".json")
    for location in (folder, parent):
        if not location or not (location/receipt).is_file() or not (location/name).is_file():
            continue
        record = json.loads((location/receipt).read_text())
        if record.get("sha256") != _digest(_local(location, name)):
            continue
        if location != folder:
            shutil.copyfile(location/name, folder/name)
            shutil.copyfile(location/receipt, folder/receipt)
        return record
    response = bridge("asset", {"session_id":project.session_id, "scene":request})
    if response["kind"] != request["visual"]:
        raise ValueError("추가 컷의 소재 형식이 요청과 다릅니다")
    data = base64.b64decode(response.pop("data"), validate=True)
    (folder/name).write_bytes(data)
    record = {**response, "asset":name, "sha256":hashlib.sha256(data).hexdigest(), "request":request}
    temp = (folder/receipt).with_suffix(".tmp")
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    temp.replace(folder/receipt)
    return record


def _video_only(brief):
    # "영상 만들어" is an ordinary generation request. "영상만" excludes stills.
    return bool(re.search(r"(?:영상|비디오)(?:으로)?만(?:\s|[,.!?]|$|으로|사용|넣|쓰|제작)|"
                          r"(?:이미지|사진|정지컷)\s*(?:없이|제외)|video[ -]only|no stills",brief,re.I))


def _insert(scene, ordinal, moving):
    angles = ("tight detail shot of the subject in action", "wider establishing view from a different angle",
              "medium side view of the next action", "overhead insert of the relevant object or activity")
    angle = angles[ordinal % len(angles)]
    if ordinal >= len(angles):
        angle += " from a different camera height, lens " + str(35 + 3*ordinal) + "mm"
    prompt = (f"A {angle}, one continuous full-frame view, centered for vertical cropping. "
              f"{scene.get('image_prompt', '')[:1800]}")
    return {"visual":"video" if moving else "image", "image_prompt":prompt, "position":"after"}


def align_counts(counts, beats, minimums, locked, offset=0, limits=None):
    """Move only adjacent boundaries within four frames. No cumulative drift."""
    candidates = sorted({round((t - offset) * FPS) for t in beats})
    cursor = 0
    for i in range(len(counts) - 1):
        cursor += counts[i]
        if locked[i] or locked[i + 1]:
            continue
        for boundary in sorted(candidates, key=lambda f: abs(f - cursor)):
            delta = boundary - cursor
            if not delta or abs(delta) > 4:
                break
            left, right = counts[i] + delta, counts[i + 1] - delta
            if left < minimums[i] or right < minimums[i + 1]:
                continue
            if limits and (left > limits[i] or right > limits[i + 1]):
                continue
            counts[i:i+2] = [left, right]
            cursor = boundary
            break


def align_scenes(timeline, beats, lead=0):
    """Cut inside existing gaps. Keep narration samples and caption times fixed."""
    for left, right in zip(timeline, timeline[1:]):
        if any(s.get("duration_seconds") or not s["voice_duration"] for s in (left, right)):
            continue
        old = round(right["start"] * FPS)
        end = right["start"] + right["duration"]
        latest = right["voice_start"]
        if right.get("segments"):
            first_caption = latest + right["segments"][0]["start"] - lead
            latest = min(latest, max(right["start"], first_caption))
        for t in sorted(beats, key=lambda t: abs(round(t * FPS) - old)):
            frame = round(t * FPS)
            if frame == old or abs(frame - old) > 4:
                break
            at = frame / FPS
            if left["voice_start"] + left["voice_duration"] <= at <= latest and left["start"] < at < end:
                left["duration"] = at - left["start"]
                right.update(start=at, duration=end - at)
                break


def allocate(frames, shots):
    """Distribute whole frames. Still inserts take slack before slowing footage."""
    if frames < len(shots):
        raise ValueError("장면에 비해 컷이 너무 많습니다")
    capacities = [shot["available"] for shot in shots]
    stills = [i for i, shot in enumerate(shots) if shot["kind"] == "image"]
    video_frames = sum(n for i, n in enumerate(capacities) if i not in stills)
    if stills and frames >= video_frames + len(stills) * round(1.5 * FPS):
        extra, remainder = divmod(frames - video_frames, len(stills))
        for position, index in enumerate(stills):
            capacities[index] = extra + (position < remainder)
    result, cursor, weight = [], 0, 0
    for position, count in enumerate(capacities):
        weight += count
        end = min(frames - (len(shots)-position-1), max(cursor+1, round(frames*weight/sum(capacities))))
        result.append(end-cursor)
        cursor = end
    return result


def _boundary(folder, shot, last):
    # Compare decoded pixels at the actual edit, not file hashes or thumbnails.
    # Two frames distinguish an isolated handoff from a deliberately held still.
    index = min(shot["available"], shot["frames"]) - 2 if last else 0
    if last and shot.get("skip_first"):
        index = min(shot["available"], shot["frames"] + 1) - 2
    try:
        raw = subprocess.check_output([
            "ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-i", shot["asset"],
            "-an", "-vf", f"fps={FPS}:round=near,trim=start_frame={index}", "-frames:v", "2",
            "-f", "framehash", "-hash", "sha256", "-"], cwd=folder, timeout=12)
    except (OSError, subprocess.SubprocessError):
        return None
    hashes = [line.rsplit(b",",1)[-1].strip() for line in raw.splitlines() if not line.startswith(b"#")]
    return hashes if len(hashes)==2 and hashes[0] != hashes[1] else None


def remove_shared_frames(folder, shots):
    # Adapted from Imagination Studio chain.join. Our cuts have no audio and
    # are independent, so require a matching boundary and retain output length.
    for left, right in zip(shots, shots[1:]):
        if any(s["kind"] != "video" or min(s["available"],s["frames"]) < 2 for s in (left,right)):
            continue
        if right["frames"] > round((right["available"] - 1) * MAX_STRETCH):
            continue
        tail = _boundary(folder, left, True)
        head = _boundary(folder, right, False) if tail else None
        if head and tail[-1] == head[0]:
            right["skip_first"] = True


def _encode(folder, target, cuts, size):
    inputs, filters = [], []
    for index, cut in enumerate(cuts):
        n = cut["frames"]
        still = cut["kind"] == "image"
        if still:
            inputs.extend(["-loop", "1", "-framerate", str(FPS)])
        inputs.extend(["-threads", "2", "-i", cut["asset"]])
        # Reset time at each edit. Never rewind the input video.
        available = cut["available"] - int(cut.get("skip_first", False))
        rate = available/n if cut.get("retime_full") else min(1, available/n)
        speed = "" if still else f"settb=AVTB,setpts=(PTS-STARTPTS)/{rate:.10f},fps={FPS}:round=near,tpad=stop=2:stop_mode=clone,"
        if cut.get("skip_first"):
            speed = f"fps={FPS}:round=near,trim=start_frame=1," + speed
        filters.append(f"[{index}:v]{speed}trim=end_frame={n},setpts=N/({FPS}*TB),"
                       f"scale={size}:force_original_aspect_ratio=increase,crop={size},setsar=1,format=yuv420p[v{index}]")
    filters.append("".join(f"[v{i}]" for i in range(len(cuts))) + f"concat=n={len(cuts)}:v=1:a=0[out]")
    total = sum(c["frames"] for c in cuts)
    temp = folder / f"{target.stem}.part.mp4"
    try:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-cpucount", "2", "-filter_complex_threads", "1", *inputs,
                        "-filter_complex", ";".join(filters), "-map", "[out]", "-an", "-frames:v", str(total),
                        "-r", str(FPS), "-c:v", "libx264", "-g", str(FPS), "-crf", "17", "-preset", "veryfast",
                        "-threads", "2", str(temp)], cwd=folder, check=True, timeout=210)
        if _video_frames(temp) != total:
            raise ValueError("편집된 장면의 실제 프레임 수가 다릅니다")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def assemble(project, folder, parent, scene, index, result, bridge, beats=()):
    frames = round(scene["duration"] * FPS)
    requests = list(scene.get("cutaways", []))
    fixed = result.get("fixed_edit")
    if (result["kind"]=="image" and not requests and frames > STILL_FRAMES*MAX_STRETCH
            and not (project.voice_only or fixed or scene.get("attachment_id") or scene.get("asset_id")
                     or scene.get("reuse_scene") is not None)):
        requests.append(_insert(scene, 0, False))
    if result["kind"] == "image" and (not requests or project.voice_only):
        return
    shots = []
    def include(record, before=False):
        path = _local(folder, record["asset"])
        digest = _digest(path)
        if any(shot["sha256"] == digest for shot in shots):
            raise ValueError("서로 다른 컷에 동일한 소재가 생성됐습니다. 추가 컷의 구도나 행동을 바꿔 주세요.")
        available = _video_frames(path) if record["kind"] == "video" else STILL_FRAMES
        shot = {"kind":record["kind"], "asset":record["asset"], "sha256":digest, "available":available}
        if before:
            shots.insert(len(shots)-1, shot)
        else:
            shots.append(shot)
    include(result)
    if not project.voice_only and not fixed:
        # Keep the author's ordering within both groups, independent of JSON order.
        moving = _video_only(project.brief)
        requests.sort(key=lambda r: r.get("position") != "before")
        for request in requests:
            if moving and scene.get("visual") == "video":
                request = {**request, "visual":"video"}
            include(_additional(folder, parent, request, project, bridge), request.get("position") == "before")

        while frames > round(sum(s["available"] for s in shots) * MAX_STRETCH):
            if len(shots) >= 25:
                raise ValueError("장면 길이에 맞는 고유 컷을 충분히 만들지 못했습니다")
            request = _insert(scene, len(shots)-1, moving)
            include(_additional(folder, parent, request, project, bridge))
    counts = allocate(frames, shots)
    if beats and not fixed and not project.voice_only and len(shots) > 1:
        limits = [max(n, round(s["available"] * MAX_STRETCH)) for s,n in zip(shots,counts)]
        align_counts(counts, beats, [min(FPS,n) for n in counts], [False]*len(shots),
                     scene["start"], limits)
    cursor = 0
    for shot, count in zip(shots, counts, strict=True):
        shot.update(start_frame=cursor, frames=count)
        cursor += count
    if not fixed and not project.voice_only:
        remove_shared_frames(folder, shots)
    if fixed:
        # A voice-only edit keeps the approved cut order and all original frames.
        scale = frames/shots[0]["available"]
        scene["cuts"] = [{**c, "start_frame":round(c["start_frame"]*scale),
                          "frames":round((c["start_frame"]+c["frames"])*scale)-round(c["start_frame"]*scale)}
                         for c in result["cuts"]]
    else:
        scene["cuts"] = shots
    if len(shots) == 1 and frames == shots[0]["available"]:
        return
    if fixed and frames < shots[0]["available"]:
        shots[0]["retime_full"] = True
    size = "720:1280"
    if fixed:
        # Keep the source aspect ratio when changing only a narrator's timing.
        size = "iw:ih"

    target = folder / f"edit-{index}.mp4"
    cache = target.with_suffix(".json")
    settings = {"cuts":shots, "size":size, "version":1}
    if not target.is_file() or not cache.is_file() or json.loads(cache.read_text()) != settings:
        _encode(folder, target, shots, size)
        cache.write_text(json.dumps(settings, ensure_ascii=False, indent=2))
    scene.update(kind="video", asset=target.name)
