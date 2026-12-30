import re
"""Plan -> resources -> measured audio -> model-authored design -> preview -> render."""
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from PIL import Image, ImageDraw

import assets
import audio_mix
import authoring
import fish_runtime
import music
import store
import speech as speech_input
import voice_catalog
import visual_cuts
import voice_quality
import narrators
import quote_script
from spec import Plan, Artwork, Review, saved_music_plan


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)); temp.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read(path, fallback=None):
    return json.loads(path.read_text()) if path.exists() else fallback


def parent_resources(project):
    if not project.source_job_id:
        return None, {}, []
    parent = store.get(project.source_job_id)
    if parent["session_id"] != project.session_id:
        raise ValueError("다른 대화의 제작물을 재사용할 수 없습니다")
    root = store.ROOT/project.source_job_id
    plan = saved_music_plan(read(root/"storyboard.json", {}))
    timing = read(root/"timing.json", {}).get("scenes", [])
    catalog = [{"index": index, "title": scene["title"], "kind": scene.get("kind"),
                "image_prompt": scene.get("image_prompt", ""), "narration": scene.get("narration", ""),
                "has_asset": bool(scene.get("asset") and (root/scene["asset"]).is_file())} for index, scene in enumerate(timing)]
    return root, plan, catalog


def call_author(bridge, project, phase, data, images=None):
    data = {**data, "narration_enabled": project.narration_enabled}
    if project.verified_quotes:
        data["quotation_short"] = True
    for attempt in range(3):
        try:
            return bridge("author", {"session_id": project.session_id, "phase": phase, "data": data, "images": images or []})
        except RuntimeError as error:
            if phase not in ("design", "review") or str(error).strip() != f"{phase} 단계 JSON 생성 실패" or attempt == 2:
                raise
            data = {**data, "json_repair": (
                "Previous output was invalid JSON. Reply with one compact JSON object only. "
                "Escape embedded quotes and line breaks. No markdown. "
                + ("Use simple CSS and omit optional HTML and JavaScript." if phase == "design"
                   else "Use a boolean passed, a list of issues and one sentence summary.")
            ), "json_retry": attempt + 1}


# Korean Sohee short-form speech measured around 5.5–6 chars/s including spaces.
# A short preview alone (7.9 chars/s) overestimates sustained delivery.
SOHEE_KO_RATE = 5.7


def preflight_script(project, plan, folder, bridge, stage):
    """Adjust generated text before the first take. Leave locked speech intact."""
    scenes, voice = plan["scenes"], plan["voice"]
    if (project.voice_only or project.plan or project.scenes
            or project.source_job_id or plan.get("verbatim_narration") or project.narrators
            or (folder/"speech.json").exists() or (folder/"script-budget.json").exists()):
        return plan
    lines = [s["narration"] for s in scenes]
    text = "".join(lines)
    if (voice["preset"] != "sohee" or speech_input.has_tags(text)
            or len(re.findall("[가-힣]", text)) < len(text)*.4):
        return plan
    fit = audio_mix.narration_fit(scenes, [{"duration":0} for _ in scenes],
                                  project.duration_seconds or 45, voice)
    budget = round(fit["desired_narration_seconds"] * SOHEE_KO_RATE * voice["speed"])
    if budget < 1:
        return plan
    total = sum(map(len,lines))
    # Keep plausible variations for measured tempo fitting.
    if not project.duration_seconds:
        estimate = total/(SOHEE_KO_RATE*voice["speed"]) + fit["explicit_silent_seconds"] + .4*sum(bool(x.strip()) for x in lines)
        if 30 <= estimate <= 55:
            return plan
    elif .8*budget <= total <= 1.2*budget:
        return plan
    targets = quote_script.commentary_targets(project, scenes, budget)
    if not sum(targets) or sum(targets)>budget:
        return plan
    best, distance = plan, abs(total-budget)
    report = {"target":budget, "initial":total, "candidates":[]}
    feedback = ""
    for attempt in range(2):
        current = sum(len(s["narration"]) for s in best["scenes"])
        stage(f"합성 전 대본 길이 조정 {attempt+1}/2 · {current}자 → 목표 {budget}자", 14+attempt)
        try:
            result = call_author(bridge, project, "rewrite", {
                "brief":project.brief, "scenes":quote_script.mask(project,best["scenes"]),
                "locked_quotes":quote_script.script_quotes(project),
                "feedback":f"공백 포함 전체 {budget}자 전후로 맞추세요. 현재 {current}자입니다. "+feedback,
                "measured":{"status":"too_long" if current>budget else "too_short",
                            "basis":"estimated before synthesis"},
                "desired_narration_seconds":fit["desired_narration_seconds"],
                "rewrite_length_multiplier":budget/max(1,current),
                "target_characters_per_scene":targets, "verbatim_narration":False})
            proposed = result.get("narrations") if isinstance(result,dict) else None
            if not isinstance(proposed,list) or len(proposed)!=len(lines) or any(
                    not isinstance(v,str) or bool(v.strip())!=bool(old.strip()) or speech_input.has_tags(v)
                    for v,old in zip(proposed,lines)):
                raise ValueError("장면 수와 무음 장면을 유지하고 음성 태그는 추가하지 마세요.")
            proposed = quote_script.rewrite(project,best,proposed)
            for line in proposed:
                if line.strip():
                    speech_input.directed_text(line,voice.get("instructions",""))
            updated = [{**s,"narration":v} for s,v in zip(scenes,proposed,strict=True)]
            candidate = Plan.model_validate({**plan,"scenes":updated}).model_dump()
            size = sum(map(len,proposed))
            report["candidates"].append(size)
            if abs(size-budget)<distance:
                best, distance = candidate, abs(size-budget)
            if distance<=budget*.12:
                break
            feedback=f"직전 제안은 {size}자입니다. 장면별 글자 수를 확인하세요."
        except ValueError as error:
            feedback=str(error)[:400]
            report["candidates"].append({"invalid":feedback})
    if best is not plan:
        save(folder/"storyboard-before-synthesis.json",plan)
        save(folder/"storyboard.json",best)
    report["selected"]=sum(len(s["narration"]) for s in best["scenes"])
    save(folder/"script-budget.json",report)
    return best


def narration_character_target(project, parent_plan):
    preset = project.voice_preset or parent_plan.get('voice', {}).get('preset') or 'sohee'
    sample = voice_catalog.get_voice(preset, project.session_id, project.voice_revision, allow_history=bool(project.voice_revision))
    duration = sample.get('preview_duration_seconds', 0)
    rate = len(sample.get('preview_text', '')) / duration if duration else 6
    if preset == "sohee" and re.search("[가-힣]", project.brief):
        rate = SOHEE_KO_RATE
    return min(1800, round((project.duration_seconds or 45) * .94 * rate))


def plan_project(project, folder, parent_plan, catalog, bridge):
    existing = read(folder/"storyboard.json")
    if existing and existing.get("version") in (2, 3):
        result = Plan.for_project(saved_music_plan(existing), project.narration_enabled)
        quote_script.validate(project,result)
        if project.narration_enabled and result['voice'].get('reference_revision') is None:
            reference = voice_catalog.get_voice(result['voice']['preset'], project.session_id)
            result['voice']['reference_revision'] = reference['revision']
        if result != existing:
            save(folder/'storyboard.json', result)
        return result
    if project.plan:
        result = Plan.for_project(saved_music_plan(project.plan), project.narration_enabled)
        quote_script.resolve(project,result)
        result = Plan.for_project(result, project.narration_enabled)
        check_redesign_brief(project, result, parent_plan)
    else:
        feedback = ""
        if project.verified_quotes and parent_plan:
            parent_plan = {**parent_plan,"sources":[]}
        if project.narration_enabled:
            script_settings = {"target_narration_characters": narration_character_target(project, parent_plan),
                               "voice_catalog": voice_catalog.public_catalog(project.session_id), "selected_voice": project.voice_preset}
        else:
            script_settings = {"target_caption_characters": (project.duration_seconds or 45) * 4}
        for attempt in range(3):
            raw = call_author(bridge, project, "plan", {
                "brief": project.brief, "title": project.title, "duration_seconds": project.duration_seconds or 45,
                **script_settings,
                "locked_quotes":quote_script.script_quotes(project),
                "bgm_requested": project.bgm, "narrators":project.narrators, "design_mode":project.design_mode, "source_plan": parent_plan, "reusable_scenes": catalog,
                "available_assets": assets.list_assets(project.session_id), "required_asset_ids": project.asset_ids,
                "schema": Plan.model_json_schema(), "feedback": feedback,
            })
            save(folder/f"plan-attempt-{attempt}.json", raw)
            try:
                if project.scenes and isinstance(raw, dict):
                    raw = {**raw, "scenes": [scene.model_dump() for scene in project.scenes]}
                result = Plan.for_project(raw, project.narration_enabled)
                check_redesign_brief(project, result, parent_plan)
                quote_script.resolve(project,result)
                result = Plan.for_project(result, project.narration_enabled)
                if not project.narration_enabled:
                    authoring.caption_scenes(result, project.duration_seconds)
                break
            except ValueError as error:
                feedback = str(error)[:3000]
        else:
            raise ValueError("제작 계획 형식을 고치지 못했습니다: "+feedback)
    if project.verified_quotes and project.narration_enabled:
        target=narration_character_target(project,parent_plan)
        if quote_script.needs_expansion(project,result,target):
            result=expand_quote_commentary(project,result,folder,bridge,target)
    if project.narration_enabled:
        if project.voice_preset:
            result["voice"]["preset"] = project.voice_preset
            result["voice"]["reference_revision"] = project.voice_revision
        reference = voice_catalog.get_voice(result['voice']['preset'], project.session_id, result['voice'].get('reference_revision'))
        result['voice']['reference_revision'] = reference['revision']
    music.apply_preference(project,result,parent_plan)
    result["asset_ids"] = list(dict.fromkeys(project.asset_ids+result["asset_ids"]))
    save(folder/"storyboard.json", result)
    return result


def expand_quote_commentary(project,plan,folder,bridge,target):
    # Keep the first valid plan as a fallback. A failed expansion must never
    # replace verified narration with new words attributed to the speaker.
    scenes=plan["scenes"]
    targets=quote_script.commentary_targets(project,scenes,round(target*plan["voice"]["speed"]*.9))
    feedback=""
    best=plan
    for attempt in range(2):
        raw=call_author(bridge,project,"rewrite",{
            "brief":project.brief,"scenes":quote_script.mask(project,scenes),
            "locked_quotes":quote_script.script_quotes(project),"feedback":feedback,
            "target_characters_per_scene":targets,"verbatim_narration":False,
            "measured":{"status":"too_short","basis":"estimated from voice preview before synthesis"},
            "desired_narration_seconds":(project.duration_seconds or 45)*.94,
            "rewrite_length_multiplier":sum(targets)/max(1,sum(len(s["narration"]) for s in scenes))})
        save(folder/f"quote-expansion-{attempt}.json",raw)
        try:
            proposed=raw.get("narrations",[])
            if len(proposed)!=len(scenes) or any(not isinstance(t,str) for t in proposed):
                raise ValueError("Keep the same number of narration scenes")
            lines=quote_script.rewrite(project,plan,proposed)
            updated=[{**s,"narration":t} for s,t in zip(scenes,lines,strict=True)]
            candidate=Plan.model_validate({**plan,"scenes":updated}).model_dump()
            if sum(len(speech_input.spoken_text(t)) for t in lines) > sum(
                    len(speech_input.spoken_text(s["narration"])) for s in best["scenes"]):
                best=candidate
            if not quote_script.needs_expansion(project,best,target):
                return best
            feedback="Still too short. Add specific unquoted reflections to each spoken scene to meet target_characters_per_scene."
        except ValueError as error:
            feedback=str(error)[:800]
    return best


def check_redesign_brief(project, result, parent_plan):
    if project.design_mode == "redesign" and parent_plan.get("design_brief") and " ".join(result["design_brief"].split()) == " ".join(parent_plan["design_brief"].split()):
        raise ValueError("Redesign returned the rejected design_brief unchanged. Rewrite the visual direction, including the headline treatment and removal of obsolete decoration instructions. Preserve media/audio separately from visual design.")


def select_assets(project, plan, folder, bridge):
    cached = read(folder/"selected-assets.json")
    if cached is not None:
        for record in cached:
            record["scene_asset"]=any(scene.get("visual") in ("lottie","svg") and scene.get("asset_id")==record["id"] for scene in plan["scenes"])
        save(folder/"selected-assets.json",cached)
        return cached
    selected = list(plan["asset_ids"])
    searches = []
    if not selected:
        for query in plan["lottie_queries"]:
            searches.append(assets.search(query))
        if searches:
            candidates = {item["source_url"] for result in searches for item in result["results"]}
            choice = call_author(bridge, project, "select_assets", {"brief":project.brief, "design_brief":plan["design_brief"], "results":searches})
            for url in choice.get("source_urls", [])[:3]:
                if url not in candidates:
                    raise ValueError("검색 결과에 없는 Lottie 주소를 선택했습니다")
                selected.append(assets.import_lottie(project.session_id, url)["id"])
            if not selected:
                plan["limitations"].append("요청한 Lottie 검색에서 적합한 무료 소재를 선택하지 못했습니다.")
    for scene in plan["scenes"]:
        if scene.get("asset_id"):
            selected.append(scene["asset_id"])
    records = []
    for asset_id in dict.fromkeys(selected):
        record, source = assets.get_asset(project.session_id, asset_id)
        target = folder/"assets"/asset_id
        target.mkdir(parents=True, exist_ok=True)
        for name in (record["filename"], "source.json", "license.html"):
            if (source/name).exists():
                shutil.copyfile(source/name, target/name)
        records.append({**record, "path":str((target/record["filename"]).relative_to(folder)),
                        "scene_asset": any(scene.get("visual") in ("lottie","svg") and scene.get("asset_id")==asset_id for scene in plan["scenes"])})
    save(folder/"selected-assets.json", records)
    return records


def speech_key(text, voice, session_id=None):
    reference = voice_catalog.get_voice(voice["preset"], session_id, voice.get('reference_revision'), allow_history=bool(voice.get('reference_revision')))
    payload = {"model":fish_runtime.MODEL,"text":text,"preset":voice["preset"],"speed":voice["speed"],"pause":voice["sentence_pause"],"version":2 if voice_catalog.LEGACY_REFERENCES.get(voice["preset"]) == reference["reference_sha256"] else 3}
    if speech_input.has_tags(text) or voice.get('instructions'):
        payload["version"] = 4
    if voice.get('instructions'):
        payload['instructions'] = voice['instructions']
    if reference.get('kind') == 'custom':
        payload['version'] = 5
        payload['reference_revision'] = reference['revision']
        payload['reference_text_sha256'] = reference['reference_text_sha256']
    if payload["version"] != 2:
        payload["reference_sha256"] = reference["reference_sha256"]
    return fingerprint(payload)


def fit_pace(project, plan, folder, speech, fit, attempts):
    """Test alternate tempos in isolation. Never overwrite a take with a rejected mix."""
    scenes, voice = plan["scenes"], plan["voice"]
    spoken = [i for i, scene in enumerate(scenes) if scene["narration"].strip()]
    if not all((folder/f"voice-{i}-raw.wav").is_file() and
                                               speech["items"][i].get("raw_duration") for i in spoken):
        return False
    for candidate in audio_mix.pace_options(fit, voice, len(spoken)):
        with tempfile.TemporaryDirectory(dir=folder, prefix="pace-") as tmp:
            output = Path(tmp)
            items = [dict(item) for item in speech["items"]]
            for i in spoken:
                items[i] = audio_mix.retime_voice(items[i], folder, i, candidate, output=output)
            assigned = narrators.voices_for(project, scenes, candidate)
            measured = audio_mix.measured_fit(output, scenes, items, project.duration_seconds, candidate)
            attempts.append({**measured, "speed":candidate["speed"], "pace_trial":True})
            save(folder/"duration-fit.json", attempts)
            if measured["status"] != "fit":
                continue
            for scene, item, preset in zip(scenes, items, assigned, strict=True):
                item["fingerprint"] = speech_key(scene["narration"].strip(), preset, project.session_id)
            # A worker restart during the swap must not reuse stale timing metadata.
            (folder/"speech.json").unlink(missing_ok=True)
            for i in spoken:
                (output/f"voice-{i}.wav").replace(folder/f"voice-{i}.wav")
            plan["voice"] = candidate
            speech.update(items=items, voice=candidate, pace_fitted=True)
            save(folder/"storyboard.json", plan)
            save(folder/"speech.json", speech)
            return True
    return False


def make_speech(project, plan, folder, parent_root, parent_plan, bridge, stage, retry=0):
    fit_attempts = []
    # Length rewrites and localized gap repairs have independent budgets.
    gap_retry = 0
    gap_counts = {}
    attempt = 0
    while attempt < 3:
        if getattr(project, "series_review", False):
            quote_script.validate(project,plan)
        stage(f"Fish 음성 합성·길이 확인 {attempt+1}/3" + (f" · 구간별 무음 보정 {gap_retry}회" if gap_retry else ""), 18+attempt*2)
        voice, scenes = plan["voice"], plan["scenes"]
        current = read(folder/"speech.json", {"items":[]})
        old = read(parent_root/"speech.json", {"items":[]}) if parent_root else {"items":[]}
        items, missing = [], []
        assigned = narrators.voices_for(project, scenes, voice)
        for index, scene in enumerate(scenes):
            selected = assigned[index]
            text = scene["narration"].strip(); key = speech_key(text, selected, project.session_id)
            # Pydantic's default speed is 1, while a reloaded plan contains 1.0.
            keys = {key}
            if voice["speed"] == 1:
                alternate = 1 if isinstance(voice["speed"], float) else 1.0
                keys.add(speech_key(text, {**selected, "speed":alternate}, project.session_id))
            item = None
            if not text:
                item = {"duration":0,"segments":[],"records":[],"fingerprint":key,"text":""}
            elif index < len(current["items"]) and current["items"][index].get("fingerprint") in keys and (folder/f"voice-{index}.wav").exists():
                item = {**current["items"][index], "fingerprint":key}
            elif parent_root and not (index < len(current["items"]) and current["items"][index].get("fingerprint") in ("failed_coverage", "failed_speaker", "failed_gap")):
                for old_index, old_item in enumerate(old["items"]):
                    if old_item.get("fingerprint") in keys and (parent_root/f"voice-{old_index}.wav").exists():
                        shutil.copyfile(parent_root/f"voice-{old_index}.wav", folder/f"voice-{index}.wav")
                        raw = parent_root/f"voice-{old_index}-raw.wav"
                        target = folder/f"voice-{index}-raw.wav"
                        if raw.is_file():
                            shutil.copyfile(raw, target)
                        else:
                            target.unlink(missing_ok=True)
                        item = {**old_item, "fingerprint":key}
                        break
            items.append(item)
            if item is None:
                missing.append(index)
        if missing:
            presets = [assigned[index]["preset"] for index in missing]
            request = {"preset":presets[0],"reference_revision":assigned[missing[0]].get("reference_revision"),
                       "sentence_pause":voice["sentence_pause"]*voice["speed"]}
            if len(set(presets)) > 1:
                request["presets"] = presets
            texts = [speech_input.directed_text(scenes[i]["narration"],voice.get("instructions","")) for i in missing]
            raw = bridge("speech", {"session_id":project.session_id,"job_id":folder.name,"texts":texts,"voice":request,
                                    "speech_seed":42 + retry * 100000 + gap_retry * 300000})
            fish_runtime.check_model(raw)
            if "presets" not in request:
                ref = voice_catalog.get_voice(presets[0],project.session_id,request["reference_revision"],allow_history=True)
                if raw.get("voice_preset") != presets[0] or raw.get("reference_sha256") != ref["reference_sha256"]:
                    raise ValueError("요청한 음성과 실제 Fish 참조 음성이 일치하지 않습니다")
            if len(raw.get("items", [])) != len(missing):
                raise ValueError("음성 합성 결과 개수가 다릅니다")
            for index,item in zip(missing,raw["items"],strict=True):
                selected = assigned[index]
                ref = voice_catalog.get_voice(selected["preset"],project.session_id,selected.get("reference_revision"),allow_history=True)
                if (item.get("voice_preset",raw.get("voice_preset")) != selected["preset"]
                        or item.get("reference_sha256",raw.get("reference_sha256")) != ref["reference_sha256"]):
                    raise ValueError("장면의 화자와 실제 Fish 참조 음성이 일치하지 않습니다")
                prepared = audio_mix.prepare_voice(item,folder,index,selected)
                prepared["fingerprint"] = speech_key(scenes[index]["narration"].strip(),selected,project.session_id)
                items[index] = prepared
        reference = voice_catalog.get_voice(voice["preset"], project.session_id, voice.get('reference_revision'), allow_history=bool(voice.get('reference_revision')))
        speech = {"model":fish_runtime.MODEL,"items":items,"voice":voice,"reference_source":reference.get('reference_source', '음성 참조'),"reference_sha256":reference['reference_sha256'],"reference_revision":reference['revision']}
        if not missing and current.get("pace_fitted") and current["items"] == items:
            speech["pace_fitted"] = True
        save(folder/"speech.json", speech)
        fit = audio_mix.measured_fit(folder, scenes, items, project.duration_seconds, voice)
        trial_start = len(fit_attempts)
        fit_attempts.append({**fit, "speed":voice["speed"]})
        save(folder/"duration-fit.json", fit_attempts)
        if fit["status"] == "fit" or fit_pace(project, plan, folder, speech, fit, fit_attempts):
            return speech
        # An overlong pause is an audio defect, not a request for a new script.
        # A tempo trial may have resolved the length and exposed a pause.
        # Use its diagnosis without installing its rejected audio.
        gaps = [trial for trial in fit_attempts[trial_start:] if trial["status"] == "gap_too_long"]
        if gaps:
            fit = min(gaps, key=lambda trial: trial["longest_internal_silence"])
            indices = fit.get("gap_scenes", [])
            if (indices and all(gap_counts.get(i, 0) < 2 for i in indices) and
                    not any(speech_input.has_tags(scenes[i]["narration"]) for i in indices)):
                for i in indices:
                    gap_counts[i] = gap_counts.get(i, 0) + 1
                    items[i]["fingerprint"] = "failed_gap"
                save(folder/"speech.json", speech)
                gap_retry += 1
                numbers = ", ".join(str(i+1) for i in indices)
                stage(f"{numbers}번 장면 긴 무음 감지 · 해당 음성만 다시 합성", 19)
                continue
            raise ValueError(f"내레이션 {fit.get('gap_start_seconds', 0):.2f}초 지점에 "
                             f"{fit['longest_internal_silence']:.2f}초의 긴 빈 구간이 있습니다.")
        if project.voice_only or plan["verbatim_narration"] or any(speech_input.has_tags(scene["narration"]) for scene in scenes):
            raise ValueError(f"지정한 원문 음성이 {fit['narration_seconds']:.1f}초여서 요청 길이에 맞지 않습니다. 원문이나 영상 길이를 조정해야 합니다.")
        if attempt==2:
            raise ValueError(f"내레이션 길이를 맞추지 못했습니다: {fit}. 긴 빈 구간으로 채우지 않았습니다.")
        stage("실측 음성 길이에 맞춰 로컬 모델이 대본 수정",20)
        old_narrations=[scene["narration"] for scene in scenes]
        old_spoken=[speech_input.spoken_text(text) for text in old_narrations]
        old_chars=sum(map(len,old_spoken))
        if project.verified_quotes:
            rate=old_chars/max(.01,fit["narration_seconds"])
            targets=quote_script.commentary_targets(project,scenes,round(fit["desired_narration_seconds"]*rate))
        else:
            targets=[round(len(scene["narration"])*fit["rewrite_length_multiplier"]) for scene in scenes]
        wanted_chars=sum(targets)
        if fit["status"]=="too_long":
            direction=-1
        elif fit["status"]=="too_short":
            direction=1
        else:
            raise ValueError(f"지원하지 않는 음성 검사 결과: {fit['status']}")
        def rewrite_guidance(error="",proposed=None):
            action="늘리세요" if direction>0 else "줄이세요"
            message=(f"status={fit['status']} measured={fit['narration_seconds']:.2f}s "
                     f"desired={fit['desired_narration_seconds']:.2f}s chars={old_chars} target={wanted_chars} "
                     f"per_scene={targets}. {action}")
            if proposed is not None:
                message+=f" 제안={proposed}자."
            if error:
                message+=" "+str(error)
            return message[:1600]
        rewrite_feedback = rewrite_guidance()
        for text_attempt in range(3):
            rewritten = call_author(bridge,project,"rewrite",{
                "brief":project.brief,"scenes":quote_script.mask(project,scenes),
                "locked_quotes":quote_script.script_quotes(project),"feedback":rewrite_feedback,
                "measured":fit,"desired_narration_seconds":fit["desired_narration_seconds"],
                "rewrite_length_multiplier":fit["rewrite_length_multiplier"],
                "target_characters_per_scene":targets,
                "verbatim_narration":False})
            save(folder/f"rewrite-attempt-{attempt}-{text_attempt}.json",rewritten)
            proposed_chars=None
            try:
                if not isinstance(rewritten,dict):
                    raise ValueError("수정 대본 형식이 잘못됐습니다")
                narrations = rewritten.get("narrations",[])
                if not isinstance(narrations,list) or len(narrations)!=len(scenes) or any(not isinstance(text,str) for text in narrations):
                    raise ValueError("수정 대본의 장면 수가 다릅니다")
                narrations=quote_script.rewrite(project,plan,narrations)
                proposed_chars=sum(len(speech_input.spoken_text(text)) for text in narrations)
                if (narrations==old_narrations or
                        [speech_input.spoken_text(text) for text in narrations]==old_spoken):
                    raise ValueError("직전 대본과 동일합니다. 해설에 구체적인 변화를 주세요.")
                if (direction>0 and proposed_chars<=old_chars) or (direction<0 and proposed_chars>=old_chars):
                    raise ValueError(
                        f"길이 방향이 잘못됐습니다: {old_chars}자에서 {proposed_chars}자로 "
                        f"{'늘려야' if direction>0 else '줄여야'} 합니다.")
                break
            except ValueError as error:
                rewrite_feedback=rewrite_guidance(str(error),proposed_chars)
                if text_attempt==2:
                    goal = project.duration_seconds or "30~55"
                    raise ValueError(f"목표 {goal}초에 맞는 대본을 얻지 못했습니다. "
                                     f"현재 음성 {fit['narration_seconds']:.1f}초, 수정안 3건 검증 실패. 마지막 사유 · {str(error)[:240]}") from error
        save(folder/f"storyboard-before-fit-{attempt}.json",plan)
        attempt += 1
        for scene,text in zip(scenes,narrations):
            scene["narration"]=text
        plan = Plan.model_validate(plan).model_dump()
        save(folder/"storyboard.json",plan)
    raise AssertionError("speech fitting did not finish")


class SpeechMismatch(ValueError):
    pass


def verify_speech(project, plan, speech, folder, bridge):
    if len(plan["scenes"]) != len(speech["items"]):
        raise ValueError("장면 수와 음성 수가 다릅니다")
    cache = read(folder/"coverage.json", [])
    checks=[]
    for index,(scene,item) in enumerate(zip(plan["scenes"],speech["items"])):
        if not scene["narration"].strip():
            checks.append({"passed":True,"intentional_title_scene":True});continue
        key=item["fingerprint"]
        wav = (folder/f"voice-{index}.wav").read_bytes()
        digest = hashlib.sha256(wav).hexdigest()
        if (index < len(cache) and cache[index].get("passed") and cache[index].get("fingerprint") == key
                and cache[index].get("audio_sha256") == digest):
            check=cache[index]
        else:
            check=bridge("transcribe",{"session_id":project.session_id,"audio":base64.b64encode(wav).decode(),"expected":speech_input.spoken_text(scene["narration"])})
            check.update(fingerprint=key, audio_sha256=digest)
        if check.get("passed") and check.get("transcript"):
            issue = voice_quality.ending_issue(speech_input.spoken_text(scene["narration"]), check["transcript"])
            if issue:
                check.update(passed=False, ending_issue=issue)
        checks.append(check)
    save(folder/"coverage.json",checks)
    if any(not check["passed"] for check in checks):
        for index,check in enumerate(checks):
            if not check["passed"]:
                speech["items"][index]["fingerprint"]="failed_coverage"
        save(folder/"speech.json",speech)
        raise SpeechMismatch("음성 전사에서 대본 누락·반복 또는 불일치를 발견했습니다.")
    return checks


def affected_scenes(review, audit, timeline):
    """Map one-based preview numbers to timeline indices, never to asset filenames."""
    if not review or review.get("passed") or not audit.get("previews"):
        return set()
    indices = review.get("media_frames", [])
    if not indices:
        # Older reviews did not distinguish content from layout.
        issues = " ".join(review.get("issues", []))
        if not re.search(r"character|clothing|setting|landscape|strip|collage|daylight|outfit|scenery|인물|의상|배경|장면|분할", issues, re.I):
            return set()
        indices = range(1, 5)
    return {i for number, frame in enumerate(review_frames(audit), 1) if number in indices
            for i, scene in enumerate(timeline)
            if scene["start"] <= frame["time"] < scene["start"] + scene["duration"]
            and scene["visual"] in ("image", "video") and not scene.get("attachment_id")
            and not scene.get("asset_id") and scene.get("reuse_scene") is None}


def guided_scene(scene, brief, repair):
    # Never include typography instructions or multiple storyboard panels in the image.
    context = re.split(r"(?i)자막|타이포그래피|헤드라인|글꼴|텍스트|제목|내레이션|나레이션|\b(?:typography|captions?|headline|subtitles?|GSAP|CSS|overlays?)\b", brief)[0][:390]
    if repair:
        direction = "Close, continuous side view focused on the action and props. Keep faces out of focus. "
    else:
        direction = ""
    def prompt(text):
        return ("One seamless full-height portrait composition, single viewpoint, text-free image. " + direction +
                text[:1320] + " Lighting, setting and wardrobe continuity: " + context)[:2000]
    return {**scene, "image_prompt":prompt(scene["image_prompt"]),
            "cutaways":[{**c, "image_prompt":prompt(c["image_prompt"])} for c in scene.get("cutaways", [])]}


class RepairMedia(Exception):
    pass


def make_visuals(project, plan, timeline, folder, parent_root, records, bridge, stage, beats=()):
    parent_timing = read(parent_root/"timing.json",{}).get("scenes",[]) if parent_root else []
    indexed = {record["id"]:record for record in records}
    repaired = read(folder/"media-repair.json", [])
    for index,scene in enumerate(timeline):
        label = f"장면 {index+1}/{len(timeline)}"
        base, width = 40+16*index/len(timeline), 16/len(timeline)
        if index in repaired:
            ordinal = repaired.index(index)
            label = f"검수 후 재생성 {ordinal+1}/{len(repaired)} · {index+1}번 장면"
            base, width = 62+10*ordinal/len(repaired), 10/len(repaired)
        if not repaired or index in repaired:
            stage(label+" · 소재 준비", base)
        extra_count = 0
        def cut_bridge(operation, payload):
            nonlocal extra_count
            extra_count += 1
            kind = "영상" if payload["scene"]["visual"] == "video" else "이미지"
            stage(f"{label} · 추가 {kind} {extra_count} 생성 중", base + width*extra_count/(extra_count+1))
            return bridge(operation, {**payload, "job_id":folder.name, "shot":index+1, "cutaway":True})
        cache=folder/f"asset-{index}.json"
        visual=scene["visual"]
        if (visual=="typography" and scene["duration"]>5.5 and not project.voice_only
                and not scene.get("asset_id") and scene.get("reuse_scene") is None
                and not re.search(r"자막만|텍스트만|타이포그래피만|text.only|typography.only",project.brief,re.I)):
            visual=scene["visual"]="video"
            scene["image_prompt"]=("Cinematic visual metaphor, a concrete quiet action with natural light. "
                                   "No words or letters. Illustrate: "+scene.get("narration",""))[:1400]
        if (visual in ("image","video") and scene.get("image_prompt") and not project.voice_only
                and not scene.get("attachment_id") and scene.get("reuse_scene") is None
                and not scene.get("asset_id") and (index in repaired or not cache.exists()
                    or read(cache, {}).get("guided"))):
            scene = timeline[index] = guided_scene(scene, plan.get("design_brief",""), index in repaired)
            guided = True
        else:
            guided = False
        inputs={k:scene.get(k) for k in ("visual","image_prompt","attachment_id","asset_id","reuse_scene","manim","points")}
        # Generated stills and raw clips are independent of narration timing.
        old_key=fingerprint({**inputs, "duration":scene["duration"]})
        key=fingerprint(inputs) if visual in ("image","video") else old_key
        result=read(cache)
        if (result and result.get("fingerprint") in (key, old_key)
                and not (result.get("reused_from") and "loop_asset" in result)
                and (not result.get("asset") or (folder/result["asset"]).exists())):
            result.pop("loop_asset", None)
        elif visual in ("lottie","svg"):
            record=indexed.get(scene["asset_id"])
            if not record or record["kind"]!=visual:
                raise ValueError("선택한 벡터 소재가 이 장면 형식과 맞지 않습니다")
            result={"kind":"lottie" if visual=="lottie" else "image","asset":record["path"],"source":record}
        elif visual=="typography":
            result={"kind":"typography","asset":""}
        elif scene.get("reuse_scene") is not None and parent_root:
            old_index=scene["reuse_scene"]
            if old_index>=len(parent_timing):raise ValueError("재사용할 장면이 없습니다")
            old=parent_timing[old_index]
            expected="image" if visual=="image" else "video"
            source, result = visual_cuts.source_for_reuse(parent_root,old_index,old,expected,project.voice_only)
            target=f"asset-{index}"+source.suffix
            shutil.copyfile(source,folder/target)
            result.update(asset=target,reused_from={"job_id":project.source_job_id,"scene":old_index})
        elif visual=="diagram":
            data_path=folder/f"scene-{index}.json";save(data_path,scene)
            filename=f"scene-{index}.mp4"
            subprocess.run(["manim","--renderer=cairo","--fps","24","-r","720,720","--media_dir",str(folder/"manim"),"-o",filename,str(Path(__file__).with_name("manim_scene.py")),"StoryScene"],cwd=folder,env={**os.environ,"SHORTS_SCENE_JSON":str(data_path)},check=True,timeout=180)
            outputs=list((folder/"manim/videos").rglob(filename))
            if len(outputs)!=1:raise ValueError("Manim 결과 파일이 없거나 중복됐습니다")
            shutil.copyfile(outputs[0],folder/filename)
            result={"kind":"video","asset":filename,"generator":"manim"}
        elif visual in ("image","video"):
            if not scene["image_prompt"] and not scene["attachment_id"]:
                raise ValueError("장면 이미지·영상의 생성 지시 또는 첨부 ID가 필요합니다")
            kind = "영상" if visual == "video" else "이미지"
            stage(label + (" · 첨부 불러오는 중" if scene.get("attachment_id") else f" · 기본 {kind} 생성 중"), base)
            raw=bridge("asset",{"session_id":project.session_id,"job_id":folder.name,"shot":index+1,"repair":index in repaired,"scene":scene})
            target=f"asset-{index}."+("mp4" if raw["kind"]=="video" else "png")
            (folder/target).write_bytes(base64.b64decode(raw.pop("data"),validate=True))
            result={**raw,"asset":target,"guided":guided}
        else:raise ValueError("지원하지 않는 장면 종류")
        result["fingerprint"]=key;save(cache,result)
        scene.update(kind=result["kind"],asset=result["asset"])
        if visual in ("image","video"):
            visual_cuts.assemble(project,folder,parent_root,scene,index,result,cut_bridge,beats)
    return timeline


def review_frames(audit):
    frames = audit["previews"]
    # Keep the early exposure check in the report. A staggered title can still
    # be revealing its last line then, so use its steady state for visual review.
    title = next((f for f in frames if f.get("steady_title")), None)
    if not title:
        return frames[::max(1, len(frames)//3)][:4]
    body = [f for f in frames if f.get("scene") and f["time"] > title["time"]]
    if len(body) > 3:
        body = [body[len(body)//3], body[2*len(body)//3], body[-1]]
    return [title, *body]


def previews(folder, audit):
    frames=audit["previews"]
    if not frames:raise ValueError("미리보기 프레임이 없습니다")
    thumb_w,thumb_h=240,427
    sheet=Image.new("RGB",(min(3,len(frames))*thumb_w,((len(frames)+2)//3)*(thumb_h+28)),"#121212")
    draw=ImageDraw.Draw(sheet)
    for index,frame in enumerate(frames):
        source=Image.open(folder/frame["file"]).convert("RGB");source.thumbnail((thumb_w,thumb_h))
        x,y=(index%3)*thumb_w,(index//3)*(thumb_h+28)
        sheet.paste(source,(x,y));draw.text((x+8,y+thumb_h+5),f"{frame['time']:.2f}s",fill="white")
    sheet.save(folder/"preview-sheet.jpg",quality=85)
    images=[]
    for frame in review_frames(audit):
        image=Image.open(folder/frame["file"]).convert("RGB");image.thumbnail((360,640))
        import io
        data=io.BytesIO();image.save(data,format="JPEG",quality=82)
        images.append("data:image/jpeg;base64,"+base64.b64encode(data.getvalue()).decode())
    return images


def design_media_sheet(folder, timeline):
    selected = timeline[::max(1,len(timeline)//3)][:3]
    sheet = Image.new("RGB",(360*len(selected),640),"#202020")
    found = False
    for index,scene in enumerate(selected):
        path = folder/scene.get("asset", "missing")
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp") or not path.is_file():
            continue
        picture = Image.open(path).convert("RGB"); picture.thumbnail((360,640))
        sheet.paste(picture,(index*360,0)); found=True
    if not found:
        return []
    import io
    data=io.BytesIO();sheet.save(data,format="JPEG",quality=80)
    return ["data:image/jpeg;base64,"+base64.b64encode(data.getvalue()).decode()]


def reused_visual_review(project, plan, folder, parent_root, authored, audit):
    """Reuse approved visuals only when their content/code are identical.

    Voice changes still run a fresh browser audit of the new caption/media
    timing. Do not re-author or re-judge the user's unchanged visual choices.
    """
    if not project.voice_only or not parent_root or not audit.get('passed'):
        return None
    prior_quality = read(parent_root/'quality.json', {})
    prior_review = prior_quality.get('verification', {}).get('visual_review', {})
    if not prior_quality.get('passed') or not prior_review.get('passed'):
        return None
    if authored.get('template_sha256') != prior_quality.get('applied', {}).get('template', {}).get('template_sha256'):
        return None
    if read(folder/'artwork.json') != read(parent_root/'artwork.json'):
        return None
    previous = read(parent_root/'storyboard.json', {})
    def visual_content(value):
        result = {key:value.get(key) for key in ['title','design_brief','captions','headline','music','asset_ids']}
        result['scenes'] = [{k:v for k,v in scene.items() if k != 'reuse_scene' and (k != 'cutaways' or v)} for scene in value.get('scenes', [])]
        return result
    if visual_content(plan) != visual_content(previous):
        return None
    return {'passed': True, 'issues': [],
            'summary': 'Original approved artwork, scene inputs and text are unchanged. Fresh browser layout/media/caption timing checks passed for this voice revision.',
            'reused_from': project.source_job_id,
            'scope': 'Unchanged source visual review reused; new output timing audited in the browser.'}


def audit_artwork(folder, spec, artwork):
    authored = authoring.compile_composition(folder, spec, artwork)
    (folder/"audit.json").unlink(missing_ok=True)
    lint = subprocess.run(["hyperframes", "lint", str(folder)], cwd=folder, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=60)
    (folder/"lint.txt").write_text(lint.stdout)
    if lint.returncode:
        raise ValueError("HyperFrames lint: "+lint.stdout[-6000:])
    subprocess.run(["node", str(Path(__file__).with_name("audit.mjs")), str(folder)],
                   cwd=folder, check=False, timeout=90)
    return authored, read(folder/"audit.json")


def design_project(project, plan, timeline, duration, records, folder, parent_root, bridge, stage):
    spec=authoring.specification(plan,timeline,duration,records)
    quote_script.check_captions(project,spec)
    artwork=read(folder/"artwork.json")
    prior=read(parent_root/"artwork.json") if parent_root else None
    if project.template_id and artwork is None and not project.voice_only:
        prior=authoring.get_template(project.session_id,project.template_id)["artwork"]
    if project.voice_only:
        if prior is None: raise ValueError("음성만 바꿀 원본 디자인이 없습니다")
        artwork=prior
    elif project.design_mode == "preserve" and artwork is None:
        artwork=prior
    guide=read(Path(__file__).with_name("design_reference.json"))
    media_images=design_media_sheet(folder,timeline)
    feedback=read(folder/"design-feedback.json",[])
    # Retry a saved lint failure locally if the current compiler knows how
    # to normalize it. Still run lint, browser audit and visual review.
    if artwork and feedback and all(i.get("code") == "composition_error" for i in feedback):
        try:
            normalized = authoring.validate_artwork(artwork)
        except ValueError:
            pass
        else:
            if normalized != artwork:
                artwork, feedback = normalized, []
    previous_audit=read(folder/"audit.json")
    if previous_audit and not previous_audit.get("passed"):
        feedback=previous_audit.get("issues",[])[:20]
        if artwork and not project.voice_only:
            repaired = authoring.repair_text_position(spec, artwork, previous_audit)
            if repaired:
                artwork, feedback = repaired, []
    fallback_allowed = not (project.voice_only or project.template_id or project.design_mode == "preserve")
    seen = set()
    for attempt in range(1 if project.voice_only else 3 + int(fallback_allowed)):
        save(folder/"design-feedback.json",feedback)
        fallback = attempt == 3
        if not fallback:
            stage(f"로컬 모델 템플릿 작성·검사 {attempt+1}/3",68)
        if feedback and not project.voice_only and not fallback:
            adjusted = authoring.repair_opening(spec, artwork, read(folder/"audit.json"), feedback)
            if adjusted:
                save(folder/f"artwork-before-opening-{attempt}.json", artwork)
                stage("도입 화면의 제목·영상·자막 영역 분리 후 재검사", 69)
                artwork, feedback = adjusted, []
        if feedback:
            rules=spec["caption_rules"]
            feedback=[*feedback[:12],{"code":"repair_guidance","message":f"Keep the entire caption text rectangle inside x={720*rules['safe_x']:.0f}..{720*(1-rules['safe_x']):.0f}, y={1280*rules['safe_top']:.0f}..{1280*rules['safe_bottom']:.0f}. For wrapping, set an explicit .caption width that fits the safe span; max-width alone with left:50% shrinks an absolutely positioned box to 360px. Use the supplied .line elements without extra wrapping, at least {rules['min_font_px']}px. Caption fades must start at each caption's supplied start and finish within .15 sec. Do not duplicate renderer-owned IDs or declare spec/tl."}]
            if spec.get("headline_rules"):
                rules=spec["headline_rules"]
                feedback.append({"code":"headline_repair_guidance","message":f"Entire #project-title box including padding must fit x={720*rules['safe_left']:.0f}..{720*rules['safe_right']:.0f}, y={1280*rules['safe_top']:.0f}..{1280*rules['safe_bottom']:.0f}. Maximum width {720*(rules['safe_right']-rules['safe_left']):.0f}px; text minimum {rules['min_font_px']}px. Use the .headline-line spans and respect the requested opening duration."})
        if not fallback and (artwork is None or (feedback and not project.voice_only)):
            try:
                artwork=call_author(bridge,project,"design",{"brief":project.brief,"contract":authoring.CONTRACT,"spec":spec,"schema":Artwork.model_json_schema(),"design_mode":project.design_mode,"reference_guide":guide,"media_contact_sheet":"Actual scene media, in order; use subject placement when composing text.","previous_artwork":artwork or (prior if project.design_mode == "preserve" else None),"feedback":feedback},media_images)
            except RuntimeError as exc:
                if not fallback_allowed or str(exc).strip() != "design 단계 JSON 생성 실패":
                    raise
                fallback = True
        if not fallback:
            if not isinstance(artwork, dict):
                feedback = [{"code":"composition_error","message":"Expected a JSON object."}]
                continue
            key = fingerprint([artwork.get(k) for k in ("css","javascript","overlays_html","highlights")])
            if key in seen:
                if not fallback_allowed:
                    feedback = [{"code":"unchanged_design","message":"Change the failing layout code."}]
                    continue
                fallback = True
            seen.add(key)
        if fallback:
            stage("기존 장면과 자막을 유지해 기본 레이아웃 검사", 69)
            artwork = authoring.recovery_layout(spec)
        save(folder/f"artwork-attempt-{attempt}.json",artwork)
        try:
            quote_script.check_artwork(project,artwork)
            authored, audit = audit_artwork(folder, spec, artwork)
            if audit and not audit["passed"] and not project.voice_only:
                if fallback_allowed and any(i["code"]=="typography_artwork_invisible" for i in audit["issues"]):
                    save(folder/"audit-before-typography.json", audit)
                    stage("보이지 않는 문자 장면 장식 복구·재검사",69)
                    artwork = authoring.recovery_layout(spec)
                    fallback = True
                    authored, audit = audit_artwork(folder, spec, artwork)
            if audit and not audit["passed"] and not project.voice_only:
                adjusted = authoring.repair_text_position(spec, artwork, audit)
                if adjusted:
                    save(folder/f"audit-before-position-{attempt}.json", audit)
                    stage("제목·자막 위치 보정 후 화면 재검사", 69)
                    artwork = adjusted
                    authored, audit = audit_artwork(folder, spec, artwork)
            if not audit or not audit["passed"]:
                feedback=(audit or {}).get("issues",[{"code":"audit_missing"}])[:20]
                if fallback: break
                continue
            if fallback or artwork.get("name") == "읽기 중심 대체 레이아웃":
                authored["author"]="layout_recovery"
            images=previews(folder,audit)
            reused = reused_visual_review(project, plan, folder, parent_root, authored, audit)
            if reused is not None:
                stage("원본 디자인 검수 재사용·새 타이밍 검사 완료",72)
                save(folder/'visual-review.json', reused)
                save(folder/'design-feedback.json', [])
                return authored,audit,reused
            stage("로컬 비전 모델이 실제 미리보기 검사",72)
            samples = {s["time"]:s for s in audit["samples"]}
            selected = [samples[f["time"]] for f in review_frames(audit)]
            caption_text = {c["id"]:c["text"] for c in spec["captions"]}
            review=call_author(bridge,project,"review",{
                "brief":project.brief, "design_brief":plan["design_brief"],
                "canvas_pixels":{"width":spec["width"], "height":spec["height"]},
                "preview_actions":[next((scene.get("image_prompt","")[:360] for scene in timeline
                    if scene["start"] <= frame["time"] < scene["start"]+scene["duration"]), "") for frame in selected],
                "preview_times_seconds":[s["time"] for s in selected],
                "applied_caption_styles":[[{**c, "text":caption_text[c["id"]]} for c in s["styles"]] for s in selected],
                "headline_rules":spec.get("headline_rules"),
                "measured_headline_styles":[s.get("headline") for s in selected],
                "scene_kinds":[s["kind"] for s in timeline],
                "preview_kinds":[next((s["kind"] for s in timeline if s["start"] <= frame["time"] < s["start"]+s["duration"]), "") for frame in selected],
                "layout_recovery":authored.get("author")=="layout_recovery",
                "browser_verified_caption_constraints":spec["caption_rules"],
                "caption_safe_pixels":spec["caption_safe_pixels"],
                "asset_visible_pixels":audit.get("asset_pixels",[]),
                "review_scope":"Typography scenes intentionally use lettering and graphic compositions instead of photos. Check visual interest and legibility in that style. Measurements are in original canvas pixels, in the same order as the scaled previews. The browser has verified literal caption lengths, line counts, font sizes and bounds. Do not recount Korean characters from pixels or speculate about timing from still images. Imported Lottie assets are animated and can have blank frames. Positive visible pixel measurements confirm use. Each image is one instant from a different shot. Do not require all narrative events in these samples or full sentences in a caption fragment. Judge actual steady-state layout, contrast and clear visible problems."
            },images)
            review=Review.model_validate(review).model_dump()
            save(folder/"visual-review.json",review)
            if not review.get("passed"):
                if (not project.voice_only and not (folder/"media-repair.json").exists()
                        and affected_scenes(review, audit, timeline)):
                    raise RepairMedia()
                if (project.series_review and (folder/"media-repair.json").exists()
                        and affected_scenes(review, audit, timeline) and (fallback or review["media_frames"])):
                    stage("장면 재생성 후에도 검수 의견이 남아 수동 확인 필요", 73)
                    review["manual_review_required"] = True
                    save(folder/"visual-review.json", review)
                    return authored, audit, review
                feedback=[{"code":"visual_review","issues":review.get("issues",[])}]
                if fallback: break
                continue
            save(folder/"design-feedback.json",[])
            return authored,audit,review
        except (ValueError,subprocess.CalledProcessError,subprocess.TimeoutExpired) as error:
            feedback=[{"code":"composition_error","message":str(error)[:3000]}]
            if fallback: break
    save(folder/"design-feedback.json",feedback)
    raise ValueError("템플릿 검사에서 문제를 고치지 못했습니다: "+json.dumps(feedback,ensure_ascii=False))


def checked_narration(project, plan, folder, parent_root, parent_plan, bridge, stage):
    for attempt in range(3):
        speech = make_speech(project,plan,folder,parent_root,parent_plan,bridge,stage,retry=attempt)
        plan = read(folder/"storyboard.json")
        timeline,duration,fit = audio_mix.timeline(plan["scenes"],speech["items"],project.duration_seconds,plan["voice"])
        narration = audio_mix.narration_track(folder, timeline, duration)
        if narration["longest_internal_silence"] > audio_mix.gap_limit(plan["voice"]):
            raise ValueError(f"내레이션 전용 트랙에 긴 빈 구간이 있습니다: {narration['longest_internal_silence']:.2f}초")
        stage(f"참조 음성·장면별 화자 일치 검사 {attempt+1}/3", 32)
        report = narrators.verify(project,folder,plan,timeline,bridge)
        if report["passed"]:
            stage("음성 전사·대본 누락 검사",35)
            try:
                coverage = verify_speech(project,plan,speech,folder,bridge)
            except SpeechMismatch:
                if attempt == 2:
                    raise
                stage("전사 불일치 장면만 다시 합성", 35)
                continue
            return plan,speech,timeline,duration,fit,narration,report,coverage
        save(folder/f"speaker-rejected-{attempt}.json", report)
        for index in report["rejected"]:
            speech["items"][index]["fingerprint"] = "failed_speaker"
        save(folder/"speech.json",speech)
        numbers = ", ".join(str(i+1) for i in report["rejected"])
        if attempt == 2:
            raise ValueError(f"{numbers}번 장면의 내레이터가 합성 후에도 참조 음성과 다릅니다. 렌더링을 중단했습니다.")
        stage(f"화자 불일치 장면만 다시 합성 · {numbers}번", 33)


def produce(job_id, bridge, render_frames):
    started=time.monotonic();job=store.get(job_id);project=store.Project.model_validate(job["project"])
    if project.series_review:
        # Applies to persisted 60-second jobs on retry as well as new requests.
        project=project.model_copy(update={"duration_seconds":0})
    folder=store.ROOT/job_id;folder.mkdir(exist_ok=True)
    (folder/"error.txt").unlink(missing_ok=True)
    high_water = 0
    def stage(label,progress):
        nonlocal high_water
        high_water = max(high_water, progress)
        store.update(job_id,"running",label,high_water)
        print(label,flush=True)
    stage("요구사항·제작 계획 구성",5)
    parent_root,parent_plan,catalog=parent_resources(project)
    plan=plan_project(project,folder,parent_plan,catalog,bridge)
    if not project.narration_enabled:
        stage("장면별 자막 분할·읽기 시간 검사",8)
        timeline, duration, fit = authoring.caption_scenes(plan, project.duration_seconds)
    stage("상용 사용 가능한 애니메이션 소재 준비",10)
    records=select_assets(project,plan,folder,bridge)
    save(folder/"storyboard.json",plan)
    if project.narration_enabled:
        plan = preflight_script(project,plan,folder,bridge,stage)
        plan,speech,timeline,duration,fit,narration,speakers,coverage = checked_narration(
            project,plan,folder,parent_root,parent_plan,bridge,stage)
    quote_script.validate(project,plan)
    stage("배경음악 준비",38)
    music_record=music.prepare(project,plan,folder,parent_root,duration,bridge)
    beats = ()
    if music_record["kind"] == "generated" and not project.voice_only:
        beats = music.beat_times(folder / "bgm.wav")
        if beats:
            if project.narration_enabled:
                visual_cuts.align_scenes(timeline, beats, plan["captions"]["lead_seconds"])
            else:
                timeline, duration, fit = authoring.caption_scenes(plan, project.duration_seconds, beats)
    repair_file = folder/"media-repair.json"
    for trial in range(2):
        if not project.voice_only and not repair_file.exists():
            prior = read(folder/"visual-review.json", {})
            rejected = affected_scenes(prior, read(folder/"audit.json", {}), timeline)
            if rejected:
                save(folder/"review-before-repair.json", prior)
                save(repair_file, sorted(rejected))
                save(folder/"design-feedback.json", [])
                stage("검수 지적 장면 재생성 · " + ", ".join(str(i+1) for i in sorted(rejected)), 62)
        visuals=make_visuals(project,plan,[dict(scene) for scene in timeline],folder,parent_root,records,bridge,stage,beats)
        save(folder/"timing.json",{"duration":duration,"scenes":visuals,"beats":beats})
        try:
            def review_stage(label, pct):
                if repair_file.exists():
                    stage("재검수 · "+label, 72+(pct-68)*0.5)
                else:
                    stage(label, 57+(pct-68))
            authored,audit,review=design_project(project,plan,visuals,duration,records,folder,parent_root,bridge,review_stage)
        except RepairMedia:
            if trial: raise
            continue
        timeline=visuals
        break
    caption_styles=[row for sample in audit["samples"] for row in sample["styles"]]
    applied={"duration_seconds":duration,"scene_count":len(timeline),"scene_kinds":[scene["visual"] for scene in timeline],
             "shot_counts":[len(scene.get("cuts", [])) or 1 for scene in timeline],
             "template":authored,"template_id":project.template_id,"design_mode":project.design_mode,"headline":plan.get("headline"),"headline_styles":[s["headline"] for s in audit["samples"] if s.get("headline")][:8],"caption_styles":caption_styles[:8],
             "narration_enabled": project.narration_enabled, "narrators": [], "voice_preset": None, "narration_seconds": 0,
             "music_kind": plan["music"]["kind"], "music_gain": audio_mix.music_gain(plan["music"], project.narration_enabled), "music": music_record,
             "animation_assets":[{k:a.get(k) for k in ("id","name","kind","source_url","license","license_url","creator")} for a in records]}
    limitations=plan["limitations"]+read(folder/"artwork.json")["limitations"]
    verification = {"browser_layout": audit["passed"], "animation_visible_pixels": audit.get("asset_pixels", []),
                    "visual_review": review, "duration_fit": fit}
    if project.narration_enabled:
        voice = plan["voice"]
        applied.update(narrators=project.narrators or [voice["preset"]], voice_preset=voice["preset"],
                       voice_speed=voice["speed"], sentence_pause=voice["sentence_pause"], pace_fitted=speech.get("pace_fitted", False),
                       narration_seconds=fit["narration_seconds"], narration_coverage=fit["narration_coverage"],
                       longest_narration_gap=narration["longest_internal_silence"])
        if speakers.get("distinct_speakers_confirmed") is False:
            limitations.append("비슷한 화자가 있어 각 담당 구간을 참조 음성과 개별 대조했습니다. 전체 음성에서 서로 다른 화자 수는 확인하지 못했습니다.")
        verification.update(speech_coverage=all(check["passed"] for check in coverage), speakers=speakers,
                            narration_track=narration, caption_timing="sentence timestamps with proportional phrase timing")
    else:
        verification.update(caption_timing="24 fps scene and reading time", speech_synthesis="disabled")
    if project.verified_quotes:
        verification["quotations"]={"compared_to_source":len(project.verified_quotes),"locked_script":True,
                                    "captions_checked":plan["captions"]["enabled"],"source_display":"chat_only"}
    if review.get("manual_review_required"):
        limitations.append("장면 재생성 후에도 자동 검수 미통과. 공개 전 인물과 배경을 확인하세요.")
    quality={"passed":review["passed"],"applied":applied,"verification":verification,"limitations":limitations,"elapsed_seconds":time.monotonic()-started}
    sources={"renderer":"https://github.com/heygen-com/hyperframes","template_author":"built-in recovery layout" if authored.get("author")=="layout_recovery" else "selected local model","animations":records,"content_sources":quote_script.source_records(project) or plan["sources"],"music":music_record}
    if project.narration_enabled:
        quality["speech"] = coverage
        sources.update(tts_model=fish_runtime.WEIGHTS, tts_runtime=speech["model"], voice_reference=speech["reference_source"])
    save(folder/"quality.json",quality)
    save(folder/"sources.json",sources)
    if project.preview_only:
        store.update(job_id,"preview_ready","미리보기 검사 완료",75);return
    stage("검사한 템플릿으로 영상 렌더링",75)
    render_frames(folder,job_id)
    audio_mix.mux(folder, duration, plan["music"], narration_enabled=project.narration_enabled)
    stage("완성 파일·오디오 트랙 검사",95)
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-show_format","-of","json","final.mp4"],cwd=folder))
    video=next(stream for stream in probe["streams"] if stream["codec_type"]=="video")
    audio = [stream for stream in probe["streams"] if stream["codec_type"] == "audio"]
    expect_audio = project.narration_enabled or plan["music"]["kind"] != "none"
    if not project.duration_seconds and not 30 <= float(probe["format"]["duration"]) <= 55:
        raise ValueError("완성 영상 길이가 기본 범위 30~55초를 벗어났습니다.")
    if ((video["width"], video["height"]) != (1080, 1920) or abs(float(video["duration"]) - duration) > .05
            or len(audio) != int(expect_audio) or any(abs(float(stream.get("duration", 0)) - duration) > .08 for stream in audio)
            or (plan["music"]["kind"] == "generated" and any(
                int(track.get("sample_rate", 0)) != 48000 or track.get("channels") != 2 for track in audio))):
        raise ValueError("완성본 해상도·길이·오디오 검증 실패")
    subprocess.run(["ffmpeg","-y","-v","error","-ss","1","-i","final.mp4","-frames:v","1","poster.png"],cwd=folder,check=True)
    quality.update(duration=probe["format"]["duration"],width=1080,height=1920,working_canvas=[720,1280],delivery="Lanczos",fps=video["r_frame_rate"],elapsed_seconds=time.monotonic()-started)
    quality["verification"]["final_file"]={"duration":video["duration"],"frames":video.get("nb_frames"),"audio":bool(audio)}
    save(folder/"quality.json",quality)
    store.update(job_id,"completed","완료",100)
