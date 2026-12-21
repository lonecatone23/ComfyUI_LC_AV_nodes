/**
 * Default node colors for LC Audio_Video Nodes.
 *
 * LC123 image pack:
 *   utility / sampling  #324b4b
 *   sigma / schedule    #1c6d6d
 *   io / logic          #28281E
 *
 * AV family (related teal, distinct from sigma #1c6d6d):
 *   video / pipe        #1a5a7a
 *   audio               #2a6a6a
 *   save video          #1a5a7a  (same as Create Video)
 *   save metadata       #28281E  (same io chrome as LC123 save nodes)
 *
 * Do not copy every LC123 color. computeSize is not set here — size
 * lives on each node’s own JS if added later (MINIMUM only).
 */
import { app } from "../../scripts/app.js";

const COLORS = {
    LCAvPipeOut: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCAvPipeEdit: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCCreateVideo: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCVaeDecode: { color: "#322", bgcolor: "#533" },
    LCTinyVAELoader: { color: "#322", bgcolor: "#533" },
    LCGetLatentSize: { color: "#324b4b", bgcolor: "#324b4b" },
    LCFinalFrame: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCSaveVideo: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCLoadVideo: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCPreviewVideo: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCPipeToAvPipe: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCSaveVideoMetadata: { color: "#28281E", bgcolor: "#28281E" },
    LCLoadAudio: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCAudioDuration: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCAudioCrop: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCAudioChannel: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCAudioSeparate: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCAudioEqualizer3Band: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCAudioVolume: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCFrameInterpolate: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3Destutter: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3Redo: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3RedoJoin: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3Upscale: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3UltimateUpscale: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3AudioSync: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCH3LineCuts: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCSoundPipe: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCSoundPipeEdit: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCSoundPipeOut: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCH3LipSyncPlan: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3FacePass: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3Dialogue: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCH3VoiceDesign: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCH3Story: { color: "#1a5a7a", bgcolor: "#0a0a0a" },
    LCH3StorySuite: { color: "#1a5a7a", bgcolor: "#0a0a0a" },
    LCH3Make: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3Extend: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3ExtendJoin: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3RefModMaker: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3RefModLoad: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3RefModApply: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3StoryCardPrompt: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3SaveToStory: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3ShotCard: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3Project: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3ProjectSettings: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3ProjectPath: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3ProjectMovie: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCH3ClipWindow: { color: "#1a5a7a", bgcolor: "#1a5a7a" },
    LCAudioBeats: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCAudioJoin: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCAudioLeveler: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCAudioMix: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCAudioSpace: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCAudioSpeed: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCAudioSplit: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCAudioToMidi: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCAudioTrim: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCSaveAudio: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCFoley: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCTranscribe: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCIndexTTSEngine: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCLoadVoice: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCVoiceDesign: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCVoiceShape: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCVoiceClean: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCVoiceMatch: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCVoiceChanger: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCEmotionMix: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
    LCDialogue: { color: "#2a6a6a", bgcolor: "#2a6a6a" },
};

app.registerExtension({
    name: "LC.AV.NodeColors",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        const cfg = COLORS[nodeData.name];
        if (!cfg) return;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            if (onNodeCreated) onNodeCreated.apply(this, arguments);
            this.color = cfg.color;
            this.bgcolor = cfg.bgcolor;
            if (cfg.size) this.size = cfg.size.slice();
        };
    },
});
