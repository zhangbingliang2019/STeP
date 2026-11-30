var bhvr_items = [
    "00002",
    "00003",
    "00004",
    "00006",
    "00008",
    "00009",
].map(caseId => ({
    caseId,
    steps: [
        { video: caseId + "/gt.mp4", label: "Ground truth" },
        { video: caseId + "/mode-1.mp4", label: "Closest to GT" },
        { label: "Alternate Fit", alternates: [1, 2, 3].map(i => `assets/bhvr-modes/${caseId}/alternate-${i}.mp4`) },
        { video: caseId + "/baseline.mp4", label: "Baseline" },
    ],
}));

var dmri_items = [
    {
        steps: [
            { video: "000003/Ground truth.mp4", label: "Ground truth" },
            { video: "000003/STeP.mp4", label: "Ours" },
            { video: "000003/IDM+BCS.mp4", label: "Baseline (image diffusion)" },
        ]
    },
    {
        steps: [
            { video: "000016/Ground truth.mp4", label: "Ground truth" },
            { video: "000016/STeP.mp4", label: "Ours" },
            { video: "000016/IDM+BCS.mp4", label: "Baseline (image diffusion)" },
        ]
    },
    {
        steps: [
            { video: "000007/Ground truth.mp4", label: "Ground truth" },
            { video: "000007/STeP.mp4", label: "Ours" },
            { video: "000007/IDM+BCS.mp4", label: "Baseline (image diffusion)" },
        ]
    },
    {
        steps: [
            { video: "000011/Ground truth.mp4", label: "Ground truth" },
            { video: "000011/STeP.mp4", label: "Ours" },
            { video: "000011/IDM+BCS.mp4", label: "Baseline (image diffusion)" },
        ]
    },
    {
        steps: [
            { video: "000009/Ground truth.mp4", label: "Ground truth" },
            { video: "000009/STeP.mp4", label: "Ours" },
            { video: "000009/IDM+BCS.mp4", label: "Baseline (image diffusion)" },
        ]
    },
    {
        steps: [
            { video: "000013/Ground truth.mp4", label: "Ground truth" },
            { video: "000013/STeP.mp4", label: "Ours" },
            { video: "000013/IDM+BCS.mp4", label: "Baseline (image diffusion)" },
        ]
    },
];


const bhvrSelections = Object.create(null);

function switch_bhvr_alternate(select) {
    const card = select.closest(".x-card");
    const reference = card.querySelector(".x-result-panel video");
    const video = select.closest(".x-result-panel").querySelector("video");
    bhvrSelections[select.dataset.caseId] = select.value;

    video.onloadedmetadata = () => {
        if (video.duration > 0) video.currentTime = reference.currentTime % video.duration;
    };
    video.src = select.value;
}

function bhvr_carousel_item_template(item) {
    return `<div class="x-card">
        <div class="x-row x-result-row">
            ${item.steps.map(step => {
                const alternate = step.alternates;
                const selected = alternate && (bhvrSelections[item.caseId] || alternate[0]);
                return `<div class="x-result-panel">
                    <div class="x-labels">${alternate ? `
                        <select class="x-label x-alt-select" aria-label="Select alternate fit" data-case-id="${item.caseId}" onchange="switch_bhvr_alternate(this)">
                            ${alternate.map((src, i) => `<option value="${src}"${src === selected ? " selected" : ""}>Alt. Fit ${i+1}</option>`).join("")}
                        </select>` : `<div class="x-label">${step.label}</div>`}
                    </div>
                    <div class="x-result-video">
                        <video autoplay playsinline loop muted aria-label="${step.label}" src="${selected || 'assets/bhvr-modes/' + step.video}"></video>
                    </div>
                </div>`;
            }).join("")}
        </div>
    </div>`;
}


function dmri_carousel_item_template(item) {
    html = `<div class="x-card">
                <div class="x-labels">
                </div>
                <div class="x-row" style="flex-wrap: wrap;">`
    for (let i in item.steps) {
        let step = item.steps[i];
        html += `<div style="margin: 0 16px; flex: 1 0 120px; position: relative;">
                    <div class="x-labels">
                        <div class="x-label">${step.label}</div>
                    </div>
                    <div class="x-column">
                        <div style="width: 100%; aspect-ratio: 1; overflow: hidden; border-radius: 8px;">
                            <video autoplay playsinline loop muted height="100%" src="assets/dmri-videos/${step.video}"></video>
                        </div>
                    </div>
                </div>`;
    }
    html += `</div></div>`;
    return html;
}