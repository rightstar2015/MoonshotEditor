// MoonshotEditor Premiere Pro 2024 ExtendScript (CEP) Host Script
// Automatically creates bin, imports media + per-speaker SRTs + avatars, builds sequences, places cuts & markers.

function moonshotPing() {
    var proj = app.project;
    return JSON.stringify({
        ok: true,
        appVersion: app.version,
        projectName: proj ? proj.name : ""
    });
}

function _findOrCreateBin(parentBin, name) {
    for (var i = 0; i < parentBin.children.numItems; i++) {
        var it = parentBin.children[i];
        if (it.type === ProjectItemType.BIN && it.name === name) {
            return it;
        }
    }
    return parentBin.createBin(name);
}

function _importFilesIntoBin(paths, targetBin) {
    var valid = [];
    for (var i = 0; i < paths.length; i++) {
        if (paths[i] && new File(paths[i]).exists) {
            valid.push(paths[i]);
        }
    }
    if (valid.length === 0) return;
    app.project.importFiles(valid, true, targetBin, false);
}

function _findItemByPath(bin, fsPath) {
    var norm = fsPath.toLowerCase().replace(/\\/g, "/");
    for (var i = 0; i < bin.children.numItems; i++) {
        var it = bin.children[i];
        if (it.type === ProjectItemType.CLIP) {
            var p = (it.getMediaPath() || "").toLowerCase().replace(/\\/g, "/");
            if (p === norm) return it;
        }
    }
    return null;
}

function moonshotDeliverPackage(jobJsonStr) {
    try {
        var job = JSON.parse(jobJsonStr);
        var proj = app.project;
        if (!proj) {
            return JSON.stringify({ ok: false, detail: "Premiere Pro 沒有開啟專案" });
        }
        var rootBin = _findOrCreateBin(proj.rootItem, job.bin_name || "MoonshotEditor");
        var srtBin = _findOrCreateBin(rootBin, "Subtitles");
        var avatarBin = _findOrCreateBin(rootBin, "Avatars");

        // 1. Collect and import all needed files
        var mediaPaths = [job.source_video];
        var srtPaths = [];
        for (var i = 0; i < job.clips.length; i++) {
            var c = job.clips[i];
            if (c.rendered_mp4) mediaPaths.push(c.rendered_mp4);
            if (c.main_srt) srtPaths.push(c.main_srt);
            if (c.speaker_srts) {
                for (var spk in c.speaker_srts) {
                    if (c.speaker_srts.hasOwnProperty(spk)) {
                        srtPaths.push(c.speaker_srts[spk]);
                    }
                }
            }
        }
        _importFilesIntoBin(mediaPaths, rootBin);
        _importFilesIntoBin(srtPaths, srtBin);

        if (job.avatar_assets) {
            var avPaths = [];
            for (var k in job.avatar_assets) {
                if (job.avatar_assets.hasOwnProperty(k)) avPaths.push(job.avatar_assets[k]);
            }
            _importFilesIntoBin(avPaths, avatarBin);
        }

        // 2. Build one sequence per delivered clip with timeline markers
        var created = 0;
        for (var j = 0; j < job.clips.length; j++) {
            var clip = job.clips[j];
            var targetMediaPath = (clip.format === "vertical" && clip.rendered_mp4)
                ? clip.rendered_mp4
                : job.source_video;
            var item = _findItemByPath(rootBin, targetMediaPath);
            if (!item) continue;

            var seqName = clip.id + "_" + clip.title;
            var seq = proj.createNewSequenceFromClips(seqName, [item], rootBin);
            if (!seq) continue;

            // Add editorial notes as sequence markers
            var markers = seq.markers;
            if (clip.main_srt) {
                var m0 = markers.createMarker(0);
                m0.name = "SRT: " + clip.main_srt.replace(/^.*[\\\/]/, "");
            }
            if (clip.notes && clip.segments && clip.segments.length > 0) {
                var baseIn = Number(clip.segments[0]["in"] || 0);
                for (var n = 0; n < clip.notes.length; n++) {
                    var atSec = Math.max(0, Number(clip.notes[n].at || 0) - baseIn);
                    var mk = markers.createMarker(atSec);
                    mk.name = String(clip.notes[n].text || "");
                }
            }
            created++;
        }

        return JSON.stringify({
            ok: true,
            detail: "已自動建立 " + created + " 個序列並匯入字幕與素材至 Bin: " + rootBin.name
        });
    } catch (e) {
        return JSON.stringify({ ok: false, detail: "ExtendScript 錯誤: " + String(e) });
    }
}
