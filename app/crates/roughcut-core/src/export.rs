//! FCPXML v1.9 timeline export for DaVinci Resolve / Final Cut Pro.

use crate::probe::Clip;
use crate::rational::Rational;
use crate::render::Segment;
use percent_encoding::{utf8_percent_encode, AsciiSet, CONTROLS};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

// Match Python urllib.parse.quote(path) safe="/"
const PATH_ENCODE_SET: &AsciiSet = &CONTROLS
    .add(b' ')
    .add(b'"')
    .add(b'#')
    .add(b'%')
    .add(b'<')
    .add(b'>')
    .add(b'?')
    .add(b'`')
    .add(b'{')
    .add(b'}')
    .add(b'\'')
    .add(b'&')
    .add(b'+')
    .add(b';')
    .add(b'=')
    .add(b'@')
    .add(b'[')
    .add(b']')
    .add(b'^')
    .add(b'|')
    .add(b'\\');

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn file_uri(path: &Path) -> String {
    let raw = path.to_string_lossy().replace('\\', "/");
    let encoded = utf8_percent_encode(&raw, PATH_ENCODE_SET).to_string();
    if encoded.starts_with('/') {
        format!("file://{encoded}")
    } else {
        format!("file:///{encoded}")
    }
}

pub fn write_fcpxml(
    segments: &[Segment],
    clips: &[Clip],
    out: &Path,
    name: &str,
    w: i32,
    h: i32,
    fps: Rational,
) -> std::io::Result<PathBuf> {
    let mut fmts: Vec<String> = Vec::new();
    let mut formats: HashMap<(i32, i32, Rational), String> = HashMap::new();

    let mut fmt_id = |cw: i32, ch: i32, cf: Rational| -> String {
        let key = (cw, ch, cf);
        if let Some(id) = formats.get(&key) {
            return id.clone();
        }
        let fid = format!("r{}", formats.len() + 1);
        fmts.push(format!(
            "    <format id=\"{fid}\" frameDuration=\"{}\" width=\"{cw}\" height=\"{ch}\"/>",
            cf.fcpxml_frame_duration()
        ));
        formats.insert(key, fid.clone());
        fid
    };

    let seq_fmt = fmt_id(w, h, fps);
    let used: BTreeSet<usize> = segments.iter().map(|s| s.clip_idx).collect();

    let mut asset_ids: HashMap<usize, String> = HashMap::new();
    let mut res: Vec<String> = Vec::new();
    let mut n_res = 100usize;

    for ci in used {
        let c = &clips[ci];
        let f = fmt_id(c.width, c.height, c.fps);
        let aid = format!("r{n_res}");
        n_res += 1;
        asset_ids.insert(ci, aid.clone());

        let tc_f = c.fps.mul_round(c.timecode_start);
        let max_end = segments
            .iter()
            .filter(|s| s.clip_idx == ci)
            .map(|s| {
                let start_cf = c.fps.mul_round(s.start);
                let dur_sec = Rational::from_int(s.frames).div_rational(fps);
                let dur_cf = dur_sec.mul_rational(c.fps);
                let ceil_cf = (dur_cf.num + dur_cf.den - 1) / dur_cf.den;
                start_cf + ceil_cf
            })
            .max()
            .unwrap_or(0);

        let exact_f = c.duration * c.fps.as_f64();
        let base_f = if (exact_f - exact_f.round()).abs() < 0.05 {
            exact_f.round() as i64
        } else {
            exact_f.ceil() as i64
        };
        let dur_f = 1i64.max(base_f).max(max_end);
        let src_uri = file_uri(&c.path);
        let clip_name = c.path.file_name().and_then(|n| n.to_str()).unwrap_or("clip");

        res.push(format!(
            "    <asset id=\"{aid}\" name=\"{}\" start=\"{}\" duration=\"{}\" hasVideo=\"{}\" format=\"{f}\" \
             hasAudio=\"{}\" audioSources=\"1\" audioChannels=\"{}\" audioRate=\"48000\">\n      \
             <media-rep kind=\"original-media\" src=\"{}\"/>\n    </asset>",
            xml_escape(clip_name),
            c.fps.fcpxml_time(tc_f),
            c.fps.fcpxml_time(dur_f),
            if c.has_video { 1 } else { 0 },
            if c.has_audio { 1 } else { 0 },
            c.audio_channels,
            xml_escape(&src_uri),
        ));
    }

    let mut spine = Vec::with_capacity(segments.len());
    let mut off = 0i64;
    for s in segments {
        let c = &clips[s.clip_idx];
        let tc_f = c.fps.mul_round(c.timecode_start);
        let st = tc_f + c.fps.mul_round(s.start);
        let clip_name = c.path.file_name().and_then(|n| n.to_str()).unwrap_or("clip");
        spine.push(format!(
            "          <asset-clip ref=\"{}\" name=\"{}\" offset=\"{}\" start=\"{}\" duration=\"{}\" tcFormat=\"NDF\"/>",
            asset_ids[&s.clip_idx],
            xml_escape(clip_name),
            fps.fcpxml_time(off),
            c.fps.fcpxml_time(st),
            fps.fcpxml_time(s.frames),
        ));
        off += s.frames;
    }

    let resources = fmts.into_iter().chain(res).collect::<Vec<_>>().join("\n");
    let spine_xml = spine.join("\n");

    let xml = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE fcpxml>\n\
         <fcpxml version=\"1.9\">\n  \
           <resources>\n{resources}\n  </resources>\n  \
           <library>\n    \
             <event name=\"Roughcut\">\n      \
               <project name=\"{}\">\n        \
                 <sequence format=\"{seq_fmt}\" duration=\"{}\" tcStart=\"0s\" tcFormat=\"NDF\" audioLayout=\"stereo\" audioRate=\"48k\">\n          \
                   <spine>\n{spine_xml}\n          </spine>\n        \
                 </sequence>\n      \
               </project>\n    \
             </event>\n  \
           </library>\n\
         </fcpxml>\n",
        xml_escape(name),
        fps.fcpxml_time(off),
    );

    fs::write(out, xml)?;
    Ok(out.to_path_buf())
}
