const {
  Document, Packer, Paragraph, TextRun, AlignmentType, BorderStyle
} = require('docx');
const fs = require('fs');

// ------- 外文文献翻译（中文译文）-------
// 格式：序号、原文作者、原文标题、译文标题、期刊/会议、年份/卷页
const refs = [
  {
    num: 1,
    authorsEn: "Ecker C, Rocha-Rego V, Johnston P, et al.",
    authorsCn: "艾克尔 C，罗查-雷戈 V，约翰斯顿 P，等.",
    titleEn: "Investigating the predictive value of whole-brain structural MR scans in autism: a pattern classification approach",
    titleCn: "探究全脑结构MR扫描在孤独症中的预测价值：一种模式分类方法",
    type: "J",
    journalEn: "NeuroImage",
    journalCn: "《神经影像》",
    year: "2010",
    vol: "49(1)",
    pages: "44-56",
    abstractCn: "本研究以支持向量机为分类器，联合全脑结构MRI特征与功能连接特征，对孤独症谱系障碍患者与健康对照进行区分，首次系统验证了基于全脑结构MR扫描模式分类方法的可行性，报告准确率71.4%，为后续神经影像计算辅助诊断研究奠定了方法论基础。"
  },
  {
    num: 2,
    authorsEn: "Arbabshirani M R, Plis S, Sui J, et al.",
    authorsCn: "阿尔巴布希拉尼 M R，普利斯 S，隋 J，等.",
    titleEn: "Single subject prediction of brain disorders in neuroimaging: promises and pitfalls",
    titleCn: "神经影像中单受试者脑疾病预测：前景与陷阱",
    type: "J",
    journalEn: "NeuroImage",
    journalCn: "《神经影像》",
    year: "2017",
    vol: "145",
    pages: "137-165",
    abstractCn: "本文对262项单受试者神经影像预测研究进行了系统综述，指出主成分分析（PCA）降维后送入支持向量机（SVM）是该时期的主流流程，并详细分析了小样本（n<100）引发的过拟合问题对模型可重复性的制约，系统梳理了该领域的方法论陷阱与改进方向。"
  },
  {
    num: 3,
    authorsEn: "Ktena S I, Parisot S, Ferrante E, et al.",
    authorsCn: "克特纳 S I，帕利索 S，费拉伦特 E，等.",
    titleEn: "Metric learning with spectral graph convolutions on brain connectivity networks",
    titleCn: "脑连接网络上基于谱图卷积的度量学习",
    type: "J",
    journalEn: "NeuroImage",
    journalCn: "《神经影像》",
    year: "2018",
    vol: "169",
    pages: "431-442",
    abstractCn: "本文将受试者的脑连接矩阵构造为图结构，并在此基础上提出基于谱域图卷积网络的度量学习框架，用于神经精神疾病的分类。在ABIDE孤独症数据集上的实验结果与传统方法相当，验证了图神经网络用于脑连接网络分析的可行性。"
  },
  {
    num: 4,
    authorsEn: "Kawahara J, Brown C J, Miller S P, et al.",
    authorsCn: "河原 J，布朗 C J，米勒 S P，等.",
    titleEn: "BrainNetCNN: convolutional neural networks for brain networks; towards predicting neurodevelopment",
    titleCn: "BrainNetCNN：面向脑网络的卷积神经网络——迈向神经发育预测",
    type: "J",
    journalEn: "NeuroImage",
    journalCn: "《神经影像》",
    year: "2017",
    vol: "146",
    pages: "1038-1049",
    abstractCn: "本文提出BrainNetCNN网络，将脑连接矩阵视为图像输入，设计了针对边-节点关系的专用卷积核（Edge-to-Edge、Edge-to-Node、Node-to-Graph），以端到端方式从功能连接矩阵中提取拓扑特征，在神经发育障碍分类任务上取得了优于传统方法的性能。"
  },
  {
    num: 5,
    authorsEn: "Dvornek N C, Ventola P, Pelphrey K A, et al.",
    authorsCn: "德沃内克 N C，文托拉 P，佩尔弗雷 K A，等.",
    titleEn: "Identifying autism from resting-state fMRI using long short-term memory networks",
    titleCn: "利用长短时记忆网络从静息态fMRI中识别孤独症",
    type: "C",
    conferenceEn: "Machine Learning in Medical Imaging (MLMI)",
    conferenceCn: "医学影像机器学习国际研讨会（MLMI）",
    publisher: "Springer",
    year: "2017",
    pages: "362-370",
    abstractCn: "本文首次将长短时记忆网络（LSTM）引入静息态fMRI分类任务，将每位受试者的400维ROI时序直接输入LSTM，无需预先计算功能连接矩阵，在ABIDE孤独症数据集上取得68.5%的准确率，开创了端到端时序建模的研究范式。"
  },
  {
    num: 6,
    authorsEn: "Schaefer A, Kong R, Gordon E M, et al.",
    authorsCn: "谢弗 A，孔 R，戈登 E M，等.",
    titleEn: "Local-global parcellation of the human cerebral cortex from intrinsic functional connectivity MRI",
    titleCn: "基于内在功能连接MRI的人类大脑皮层局部-全局分区",
    type: "J",
    journalEn: "Cerebral Cortex",
    journalCn: "《大脑皮层》",
    year: "2018",
    vol: "28(9)",
    pages: "3095-3114",
    abstractCn: "本文利用1489名受试者的静息态fMRI数据，通过梯度驱动边界估计结合局部与全局功能均质性优化，构建了Schaefer 2018图谱（包含100/200/400/600/800等多种分辨率版本），并与Yeo七网络功能分区对应，在功能均质性指标上优于传统解剖图谱（AAL、Brodmann区），已成为脑功能网络研究的常用标准分区图谱。"
  },
  {
    num: 7,
    authorsEn: "Cho K, van Merriënboer B, Gulcehre C, et al.",
    authorsCn: "赵 K，范·梅里恩伯尔 B，古勒赫雷 C，等.",
    titleEn: "Learning phrase representations using RNN encoder-decoder for statistical machine translation",
    titleCn: "使用RNN编码器-解码器学习用于统计机器翻译的短语表示",
    type: "C",
    conferenceEn: "Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)",
    conferenceCn: "2014年自然语言处理经验方法会议（EMNLP）论文集",
    year: "2014",
    pages: "1724-1734",
    abstractCn: "本文提出了基于RNN编码器-解码器的序列到序列学习框架，并在此基础上首次提出门控循环单元（GRU），通过更新门与重置门控制历史信息的保留与遗忘，以更少参数实现了与LSTM相当的序列建模性能，成为后续时序建模研究的重要基础。"
  },
  {
    num: 8,
    authorsEn: "Bahdanau D, Cho K, Bengio Y.",
    authorsCn: "巴达瑙 D，赵 K，本吉奥 Y.",
    titleEn: "Neural machine translation by jointly learning to align and translate",
    titleCn: "通过共同学习对齐与翻译的神经机器翻译",
    type: "C",
    conferenceEn: "3rd International Conference on Learning Representations (ICLR)",
    conferenceCn: "第3届国际学习表征会议（ICLR）",
    year: "2015",
    abstractCn: "本文提出了注意力机制（Attention Mechanism）的开创性框架，允许解码器在每个时间步动态聚焦于编码器输入序列的不同位置，通过对齐分数学习软性对齐关系，显著提升了神经机器翻译在长句上的性能，所提出的注意力机制已被广泛迁移至图像、语音、生物医学等多个领域的深度学习模型中。"
  },
  {
    num: 9,
    authorsEn: "Whitfield-Gabrieli S, Ford J M.",
    authorsCn: "惠特菲尔德-加布里埃利 S，福特 J M.",
    titleEn: "Default mode network activity and connectivity in psychopathology",
    titleCn: "精神病理学中的默认模式网络活动与功能连接",
    type: "J",
    journalEn: "Annual Review of Clinical Psychology",
    journalCn: "《临床心理学年度综述》",
    year: "2012",
    vol: "8",
    pages: "49-76",
    abstractCn: "本综述系统梳理了默认模式网络（DMN）在多种精神疾病（包括精神分裂症、重度抑郁障碍、焦虑障碍等）中的活动与功能连接异常，指出精神分裂症患者存在DMN静息去激活不足及内侧前额叶-后扣带回连接减弱的规律性发现，为将DMN异常作为精神疾病影像学生物标志物提供了文献依据。"
  },
  {
    num: 10,
    authorsEn: "Karim F, Majumdar S, Darabi H, et al.",
    authorsCn: "卡里姆 F，马朱姆达 S，达拉比 H，等.",
    titleEn: "Multivariate LSTM-FCNs for time series classification",
    titleCn: "用于时间序列分类的多变量LSTM-FCN",
    type: "J",
    journalEn: "Neural Networks",
    journalCn: "《神经网络》",
    year: "2019",
    vol: "116",
    pages: "237-245",
    abstractCn: "本文提出LSTM-FCN和ALSTM-FCN框架，将长短时记忆网络与全卷积网络并联组合用于多变量时间序列分类，证明了多尺度卷积与循环结构的混合架构在时间序列分类任务中能够同时捕获短时振荡与长周期趋势，在多个基准数据集上取得了当时最优的分类性能。"
  },
  {
    num: 11,
    authorsEn: "Pedregosa F, Varoquaux G, Gramfort A, et al.",
    authorsCn: "佩德雷戈萨 F，瓦罗夸 G，格拉马特 A，等.",
    titleEn: "Scikit-learn: machine learning in Python",
    titleCn: "Scikit-learn：Python中的机器学习",
    type: "J",
    journalEn: "Journal of Machine Learning Research",
    journalCn: "《机器学习研究杂志》",
    year: "2011",
    vol: "12",
    pages: "2825-2830",
    abstractCn: "本文介绍了Scikit-learn开源机器学习库，该库基于Python语言，集成了监督学习（SVM、随机森林、逻辑回归等）、无监督学习（K-means、PCA等）及模型评估工具，以简洁的API设计和与NumPy/SciPy的良好兼容性成为科学计算与机器学习研究的标准工具包，在神经影像计算研究中被广泛用于传统机器学习基线方法的实现。"
  },
  {
    num: 12,
    authorsEn: "Power J D, Barnes K A, Snyder A Z, et al.",
    authorsCn: "鲍尔 J D，巴恩斯 K A，斯奈德 A Z，等.",
    titleEn: "Spurious but systematic correlations in functional connectivity MRI networks arise from subject motion",
    titleCn: "功能连接MRI网络中由受试者头动引起的虚假但系统性相关",
    type: "J",
    journalEn: "NeuroImage",
    journalCn: "《神经影像》",
    year: "2012",
    vol: "59(3)",
    pages: "2142-2154",
    abstractCn: "本文发现受试者头动可在功能连接MRI中引入系统性的虚假相关信号：短距离连接往往被高估，长距离连接往往被低估。研究提出以帧位移（Framewise Displacement，FD）和DVARS作为头动评估指标，并建议采用基于头动参数回归和Scrubbing的处理策略来减轻头动对功能连接估计的影响，成为rs-fMRI预处理标准化的重要参考文献。"
  },
  {
    num: 13,
    authorsEn: "Biswal B B, Mennes M, Zuo X N, et al.",
    authorsCn: "比斯瓦尔 B B，门内斯 M，左西南 X N，等.",
    titleEn: "Toward discovery science of human brain function",
    titleCn: "迈向人类脑功能的探索科学",
    type: "J",
    journalEn: "Proceedings of the National Academy of Sciences",
    journalCn: "《美国国家科学院院刊》",
    year: "2010",
    vol: "107(10)",
    pages: "4734-4739",
    abstractCn: "本文提出并推动建立了ADHD-200、ABIDE等大规模多中心静息态fMRI共享数据集，倡导\u201c探索科学\u201d理念，主张神经影像研究应通过开放数据共享积累足够样本量以克服小样本问题，推动了脑功能网络研究从单中心小规模向多中心大规模的范式转变，所建立的开放数据共享机制为本文使用的COBRE、ABIDE等数据集奠定了基础。"
  }
];

const margin = { top: 1440, right: 1800, bottom: 1440, left: 1800 };

const children = [];

// 主标题
children.push(
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 0, after: 360 },
    children: [
      new TextRun({ text: "引用外文文献翻译", font: "黑体", size: 36, bold: true })
    ]
  })
);

children.push(
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 0, after: 200 },
    children: [
      new TextRun({ text: "Translation of Cited Foreign Literature", font: "Times New Roman", size: 28, bold: true })
    ]
  })
);

children.push(
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 0, after: 720 },
    children: [
      new TextRun({ text: "（论文题目：基于深度学习的脑功能网络分类方法研究）", font: "宋体", size: 24 })
    ]
  })
);

// 说明段
children.push(
  new Paragraph({
    spacing: { before: 0, after: 240 },
    children: [
      new TextRun({
        text: "说明：本文件收录论文《基于深度学习的脑功能网络分类方法研究》参考文献列表中全部13条英文文献的中文译文。每条文献按以下格式组织：序号、原文作者（中文音译）、原文题目、中文译题、来源期刊/会议（中文）、年份/卷期/页码，以及内容摘要（中文）。译文仅供参考，如需引用请以原文为准。",
        font: "宋体",
        size: 22,
        italics: true
      })
    ]
  })
);

children.push(
  new Paragraph({
    spacing: { before: 0, after: 480 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "000000" } },
    children: [new TextRun({ text: "" })]
  })
);

// 每条文献翻译
refs.forEach(r => {
  // 序号标题
  children.push(
    new Paragraph({
      spacing: { before: 480, after: 120 },
      children: [
        new TextRun({ text: `[${r.num}]`, font: "Times New Roman", size: 26, bold: true }),
        new TextRun({ text: "  " }),
        new TextRun({ text: r.titleCn, font: "黑体", size: 26, bold: true })
      ]
    })
  );

  // 作者（中文音译）
  children.push(
    new Paragraph({
      spacing: { before: 60, after: 60 },
      children: [
        new TextRun({ text: "【作者】", font: "黑体", size: 22, bold: true }),
        new TextRun({ text: r.authorsCn, font: "宋体", size: 22 })
      ]
    })
  );

  // 原文题目
  children.push(
    new Paragraph({
      spacing: { before: 60, after: 60 },
      children: [
        new TextRun({ text: "【原文题目】", font: "黑体", size: 22, bold: true }),
        new TextRun({ text: r.titleEn, font: "Times New Roman", size: 22, italics: true })
      ]
    })
  );

  // 来源
  let sourceText = "";
  if (r.type === "J") {
    sourceText = `${r.journalCn}（${r.journalEn}），${r.year}年，第${r.vol}卷，第${r.pages}页`;
  } else if (r.type === "C") {
    sourceText = `${r.conferenceCn}（${r.conferenceEn}）`;
    if (r.publisher) sourceText += `，${r.publisher}出版`;
    sourceText += `，${r.year}年`;
    if (r.pages) sourceText += `，第${r.pages}页`;
  }

  children.push(
    new Paragraph({
      spacing: { before: 60, after: 60 },
      children: [
        new TextRun({ text: "【来源】", font: "黑体", size: 22, bold: true }),
        new TextRun({ text: sourceText, font: "宋体", size: 22 })
      ]
    })
  );

  // 内容摘要
  children.push(
    new Paragraph({
      spacing: { before: 60, after: 60 },
      children: [
        new TextRun({ text: "【内容摘要】", font: "黑体", size: 22, bold: true }),
        new TextRun({ text: r.abstractCn, font: "宋体", size: 22 })
      ]
    })
  );

  // 分隔线
  children.push(
    new Paragraph({
      spacing: { before: 240, after: 0 },
      border: { bottom: { style: BorderStyle.DASHED, size: 3, color: "888888" } },
      children: [new TextRun({ text: "" })]
    })
  );
});

// 末尾
children.push(
  new Paragraph({
    spacing: { before: 480, after: 0 },
    children: [
      new TextRun({ text: `共计 ${refs.length} 条外文文献翻译`, font: "宋体", size: 22, italics: true })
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
  fs.writeFileSync("外文文献翻译.docx", buf);
  console.log("外文文献翻译.docx 已生成");
});
