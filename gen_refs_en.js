const {
  Document, Packer, Paragraph, TextRun, AlignmentType, HeadingLevel,
  BorderStyle, UnderlineType
} = require('docx');
const fs = require('fs');

// ------- 所有英文参考文献（原文）-------
const refs = [
  {
    num: 1,
    authors: "Ecker C, Rocha-Rego V, Johnston P, et al.",
    title: "Investigating the predictive value of whole-brain structural MR scans in autism: a pattern classification approach",
    type: "J",
    journal: "NeuroImage",
    year: "2010",
    vol: "49(1)",
    pages: "44-56"
  },
  {
    num: 2,
    authors: "Arbabshirani M R, Plis S, Sui J, et al.",
    title: "Single subject prediction of brain disorders in neuroimaging: promises and pitfalls",
    type: "J",
    journal: "NeuroImage",
    year: "2017",
    vol: "145",
    pages: "137-165"
  },
  {
    num: 3,
    authors: "Ktena S I, Parisot S, Ferrante E, et al.",
    title: "Metric learning with spectral graph convolutions on brain connectivity networks",
    type: "J",
    journal: "NeuroImage",
    year: "2018",
    vol: "169",
    pages: "431-442"
  },
  {
    num: 4,
    authors: "Kawahara J, Brown C J, Miller S P, et al.",
    title: "BrainNetCNN: convolutional neural networks for brain networks; towards predicting neurodevelopment",
    type: "J",
    journal: "NeuroImage",
    year: "2017",
    vol: "146",
    pages: "1038-1049"
  },
  {
    num: 5,
    authors: "Dvornek N C, Ventola P, Pelphrey K A, et al.",
    title: "Identifying autism from resting-state fMRI using long short-term memory networks",
    type: "C",
    conference: "Machine Learning in Medical Imaging (MLMI)",
    publisher: "Springer",
    year: "2017",
    pages: "362-370"
  },
  {
    num: 6,
    authors: "Schaefer A, Kong R, Gordon E M, et al.",
    title: "Local-global parcellation of the human cerebral cortex from intrinsic functional connectivity MRI",
    type: "J",
    journal: "Cerebral Cortex",
    year: "2018",
    vol: "28(9)",
    pages: "3095-3114"
  },
  {
    num: 7,
    authors: "Cho K, van Merriënboer B, Gulcehre C, et al.",
    title: "Learning phrase representations using RNN encoder-decoder for statistical machine translation",
    type: "C",
    conference: "Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)",
    year: "2014",
    pages: "1724-1734"
  },
  {
    num: 8,
    authors: "Bahdanau D, Cho K, Bengio Y.",
    title: "Neural machine translation by jointly learning to align and translate",
    type: "C",
    conference: "3rd International Conference on Learning Representations (ICLR)",
    year: "2015"
  },
  {
    num: 9,
    authors: "Whitfield-Gabrieli S, Ford J M.",
    title: "Default mode network activity and connectivity in psychopathology",
    type: "J",
    journal: "Annual Review of Clinical Psychology",
    year: "2012",
    vol: "8",
    pages: "49-76"
  },
  {
    num: 10,
    authors: "Karim F, Majumdar S, Darabi H, et al.",
    title: "Multivariate LSTM-FCNs for time series classification",
    type: "J",
    journal: "Neural Networks",
    year: "2019",
    vol: "116",
    pages: "237-245"
  },
  {
    num: 11,
    authors: "Pedregosa F, Varoquaux G, Gramfort A, et al.",
    title: "Scikit-learn: machine learning in Python",
    type: "J",
    journal: "Journal of Machine Learning Research",
    year: "2011",
    vol: "12",
    pages: "2825-2830"
  },
  {
    num: 12,
    authors: "Power J D, Barnes K A, Snyder A Z, et al.",
    title: "Spurious but systematic correlations in functional connectivity MRI networks arise from subject motion",
    type: "J",
    journal: "NeuroImage",
    year: "2012",
    vol: "59(3)",
    pages: "2142-2154"
  },
  {
    num: 13,
    authors: "Biswal B B, Mennes M, Zuo X N, et al.",
    title: "Toward discovery science of human brain function",
    type: "J",
    journal: "Proceedings of the National Academy of Sciences",
    year: "2010",
    vol: "107(10)",
    pages: "4734-4739"
  }
];

function buildRefText(r) {
  let text = `[${r.num}] ${r.authors} ${r.title}`;
  if (r.type === "J") {
    text += `[J]. ${r.journal}, ${r.year}, ${r.vol}: ${r.pages}.`;
  } else if (r.type === "C") {
    text += `[C]//${r.conference}. `;
    if (r.publisher) text += `${r.publisher}, `;
    text += `${r.year}`;
    if (r.pages) text += `: ${r.pages}`;
    text += ".";
  }
  return text;
}

const margin = { top: 1440, right: 1800, bottom: 1440, left: 1800 };

const children = [];

// 标题
children.push(
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 0, after: 480 },
    children: [
      new TextRun({
        text: "References (Original English)",
        font: "Times New Roman",
        size: 32,
        bold: true
      })
    ]
  })
);

children.push(
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 0, after: 200 },
    children: [
      new TextRun({
        text: "引用外文文献原文",
        font: "宋体",
        size: 28,
        bold: true
      })
    ]
  })
);

children.push(
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 0, after: 720 },
    children: [
      new TextRun({
        text: "（论文题目：基于深度学习的脑功能网络分类方法研究）",
        font: "宋体",
        size: 24
      })
    ]
  })
);

// 说明段落
children.push(
  new Paragraph({
    spacing: { before: 0, after: 480 },
    children: [
      new TextRun({
        text: "The following is the complete list of foreign (English) literature cited in the thesis. All references are formatted in accordance with Chinese national standard GB/T 7714-2015.",
        font: "Times New Roman",
        size: 24
      })
    ]
  })
);

// 分隔线段落
children.push(
  new Paragraph({
    spacing: { before: 0, after: 480 },
    border: {
      bottom: { style: BorderStyle.SINGLE, size: 6, color: "000000" }
    },
    children: [new TextRun({ text: "" })]
  })
);

// 每条文献
refs.forEach(r => {
  const text = buildRefText(r);
  children.push(
    new Paragraph({
      spacing: { before: 120, after: 360 },
      indent: { left: 0, hanging: 480 },
      children: [
        new TextRun({
          text: text,
          font: "Times New Roman",
          size: 24
        })
      ]
    })
  );
});

// 末尾说明
children.push(
  new Paragraph({
    spacing: { before: 720, after: 0 },
    border: {
      top: { style: BorderStyle.SINGLE, size: 6, color: "000000" }
    },
    children: [
      new TextRun({
        text: `共计 ${refs.length} 条外文参考文献（全部为英文文献）`,
        font: "宋体",
        size: 22,
        italics: true
      })
    ]
  })
);

const doc = new Document({
  sections: [{
    properties: {
      page: {
        size: { width: 11906, height: 16838 },
        margin
      }
    },
    children
  }]
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync("外文文献原文.docx", buf);
  console.log("外文文献原文.docx 已生成");
});
