const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  AlignmentType, BorderStyle, WidthType, VerticalAlign, ShadingType
} = require('docx');
const fs = require('fs');

const margin = { top: 1440, right: 1800, bottom: 1440, left: 1800 };

// 表格边框
const border = { style: BorderStyle.SINGLE, size: 8, color: "000000" };
const borders = { top: border, bottom: border, left: border, right: border };
const thickBorder = { style: BorderStyle.THICK, size: 12, color: "000000" };
const thickBorders = { top: thickBorder, bottom: thickBorder, left: thickBorder, right: thickBorder };

// 单元格内边距
const cellMargin = { top: 120, bottom: 120, left: 160, right: 160 };

// 页宽内容区约 = 11906 - 1800*2 = 8306 DXA
const totalWidth = 8306;

// 灰色表头背景
const headerShading = { fill: "D9D9D9", type: ShadingType.CLEAR };
const lightShading = { fill: "F2F2F2", type: ShadingType.CLEAR };

function cell(text, opts = {}) {
  const {
    bold = false, font = "宋体", size = 22, align = AlignmentType.LEFT,
    shading, vAlign = VerticalAlign.CENTER, width, runs = null,
    spacing = { before: 60, after: 60 }
  } = opts;

  const children = runs
    ? [new Paragraph({ alignment: align, spacing, children: runs })]
    : [new Paragraph({
        alignment: align, spacing,
        children: [new TextRun({ text, font, size, bold })]
      })];

  return new TableCell({
    borders,
    verticalAlign: vAlign,
    margins: cellMargin,
    ...(shading ? { shading } : {}),
    ...(width ? { width: { size: width, type: WidthType.DXA } } : {}),
    children
  });
}

function headerCell(text, width) {
  return cell(text, { bold: true, align: AlignmentType.CENTER, shading: headerShading, width, size: 22 });
}

// ---- 五次提交内容 ----
const submissions = [
  {
    num: "第一次",
    stage: "论文选题阶段",
    date: "2025年10月",
    content: [
      "1. 在导师指导下确定研究大方向为精神疾病的计算机辅助诊断，重点聚焦于精神分裂症的影像学生物标志物研究。",
      "2. 广泛检索并阅读静息态功能磁共振成像（rs-fMRI）领域的国内外文献，梳理传统机器学习方法（SVM、随机森林等）与深度学习方法（LSTM、GNN、Transformer）在脑功能网络分类中的主要进展与局限。",
      "3. 调研公开数据集资源，重点考察COBRE、ABIDE、ADHD200等数据集的样本规模、扫描参数及数据可获取性，初步确定以COBRE精神分裂症数据集作为主要实验对象。",
      "4. 与导师讨论技术路线的可行性，初步提出以多尺度卷积结合循环神经网络直接建模ROI时序信号的研究思路，区别于已有静态功能连接特征加分类器的主流流程。",
      "5. 确定毕业论文题目：《基于深度学习的脑功能网络分类方法研究》，完成选题审批并提交。"
    ]
  },
  {
    num: "第二次",
    stage: "开题报告阶段",
    date: "2025年11月",
    content: [
      "1. 系统整理并撰写国内外研究现状，分传统机器学习方法（SVM-FC、PCA降维等）与深度学习方法（LSTM、GNN/BrainNetCNN、Transformer）两条主线进行综述，分析各类方法优缺点。",
      "2. 明确研究内容的四个组成部分：ROI时序信号提取与预处理流水线、MsRNN模型设计、基线对比与消融实验、跨数据集零样本泛化评估。",
      "3. 确定脑区分区方案采用Schaefer 2018图谱（200 Parcels，7 Networks），阐述其相较于AAL、Brodmann等传统图谱在功能均质性上的优势依据。",
      "4. 初步设计MsRNN模型框架：确定多尺度一维卷积（核尺寸k∈{3,5,9}）—空间注意力—Bi-GRU—时间注意力池化的四段式架构，明确输入张量形状（150×200）和输出规格。",
      "5. 制定实验方案，包括分层五折交叉验证策略、评估指标（ACC/F1/AUC）、超参数设置思路（Adam优化器、Early Stopping）及跨数据集泛化实验设计。",
      "6. 完成开题报告文档撰写，提交导师审阅修改后通过开题答辩。"
    ]
  },
  {
    num: "第三次",
    stage: "论文初稿阶段",
    date: "2026年1月—2月",
    content: [
      "1. 搭建实验环境（Python 3.10 + PyTorch + nilearn），完成COBRE数据集的下载与ROI时序信号提取，实现z-score标准化和分层五折划分流程，最终获得形状为（146, 150, 200）的数据矩阵。",
      "2. 按设计方案实现MsRNN模型代码（code/brainnet/models/msrnn.py），完成多尺度卷积层、空间注意力、双向GRU、时间注意力池化与分类头的逐模块编码与调试，确认总参数量约953,316个。",
      "3. 运行五折交叉验证主实验（train_cv.py），记录每折ACC/F1/AUC，最终汇总结果：ACC=0.7876±0.0405，F1=0.7807±0.0669，AUC=0.8210±0.0419。",
      "4. 实现四组基线方法（SVM-RBF、SVM-Linear、逻辑回归、随机森林）的静态功能连接特征提取与分类实验，完成定量对比，发现线性基线AUC优于深度模型，并分析原因。",
      "5. 设计并执行三种消融配置（w/o Attention、w/o Multi-Scale Conv、GRU only），量化各模块贡献，分析注意力机制对AUC提升约2.4个百分点的结果。",
      "6. 实现可解释性分析模块，提取空间注意力权重映射至200个ROI，识别DMN核心脑区（前扣带皮层、楔前叶、内侧前额叶）组间贡献差异；分析时间注意力权重的时序分布特征。",
      "7. 完成跨数据集零样本迁移实验，对ABIDE（871例）、ADHD200（30例）、UCLA（170例）进行集成模型推断，记录负迁移现象并分析域偏移原因。",
      "8. 按学校格式要求撰写论文初稿全文，包括摘要、绪论、数据章、模型章、实验章、结论章及参考文献，完成初稿提交。"
    ]
  },
  {
    num: "第四次",
    stage: "中期检查阶段",
    date: "2026年3月",
    content: [
      "1. 根据中期检查专家意见及导师反馈，逐条梳理修改建议，制定论文修改计划。",
      "2. 补充完善第2章数据集介绍部分，增加四个数据集的受试者年龄分布、性别构成及示例BOLD信号特征的图示描述（图2-2），强化数据可信度说明。",
      "3. 针对消融实验中\u201c去模块反而更好\u201d的反直觉现象，在论文中补充详细的统计分析解释：从方差视角阐明小样本下模型复杂度与方差的权衡关系，避免结论过度解读。",
      "4. 进一步明确两次独立运行之间约1.4个百分点差异的成因（PyTorch非确定性操作），在论文中规范说明消融实验比较的内部一致性前提。",
      "5. 优化论文各章节行文逻辑，规范图表编号与标题，统一参考文献格式至GB/T 7714-2015标准，检查英文标点与中文标点的一致性。",
      "6. 完成修订版论文的自查，提交中期检查报告及修改说明，经导师审核确认后完成中期检查节点。"
    ]
  },
  {
    num: "第五次",
    stage: "论文终稿阶段",
    date: "2026年4月",
    content: [
      "1. 根据指导教师终稿审阅意见对全文进行最终修订，重点核查各章节论述的逻辑完整性和前后一致性。",
      "2. 全面核对所有实验数据、图表数值与正文描述的一致性，确保表4-1至表4-4及图4-1至图4-5与代码运行结果完全吻合。",
      "3. 完成摘要中英文的最终校对，确认中英文摘要内容对应、关键词一致，英文摘要语法规范。",
      "4. 整理并规范全文13条参考文献格式，按GB/T 7714-2015标准逐条核查期刊类[J]与会议类[C]文献的著录格式，确保作者、刊名、年份、卷期、页码等信息准确无误。",
      "5. 完成论文附件材料整理：外文文献原文（13条英文参考文献）及外文文献翻译（含中文译题、作者音译及内容摘要），按学院要求格式提交。",
      "6. 进行全文查重检测，确认重复率符合学校要求，针对疑似相似内容进行语言层面的改写规范。",
      "7. 按照学院毕业论文装订规范完成最终排版，提交定稿版论文，准备答辩材料（演示文稿及演示数据），完成毕业设计全部工作。"
    ]
  }
];

const children = [];

// 论文题目标题
children.push(
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 0, after: 120 },
    children: [
      new TextRun({ text: "北京物资学院", font: "黑体", size: 28, bold: true })
    ]
  })
);

children.push(
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 0, after: 480 },
    children: [
      new TextRun({ text: "毕业论文写作记录卡", font: "黑体", size: 40, bold: true })
    ]
  })
);

// 基本信息表
children.push(
  new Table({
    width: { size: totalWidth, type: WidthType.DXA },
    columnWidths: [1600, 2200, 1600, 2906],
    rows: [
      new TableRow({
        children: [
          cell("论文题目", { bold: true, align: AlignmentType.CENTER, shading: lightShading, width: 1600 }),
          new TableCell({
            borders,
            margins: cellMargin,
            columnSpan: 3,
            width: { size: 6706, type: WidthType.DXA },
            children: [new Paragraph({
              spacing: { before: 60, after: 60 },
              children: [new TextRun({ text: "基于深度学习的脑功能网络分类方法研究", font: "宋体", size: 22 })]
            })]
          })
        ]
      }),
      new TableRow({
        children: [
          cell("学生姓名", { bold: true, align: AlignmentType.CENTER, shading: lightShading, width: 1600 }),
          cell("于昊", { width: 2200 }),
          cell("学　　号", { bold: true, align: AlignmentType.CENTER, shading: lightShading, width: 1600 }),
          cell("2221380008", { width: 2906 })
        ]
      }),
      new TableRow({
        children: [
          cell("指导教师", { bold: true, align: AlignmentType.CENTER, shading: lightShading, width: 1600 }),
          cell("邹爱笑", { width: 2200 }),
          cell("职　　称", { bold: true, align: AlignmentType.CENTER, shading: lightShading, width: 1600 }),
          cell("讲师", { width: 2906 })
        ]
      }),
      new TableRow({
        children: [
          cell("所在学院", { bold: true, align: AlignmentType.CENTER, shading: lightShading, width: 1600 }),
          cell("信息学院", { width: 2200 }),
          cell("专　　业", { bold: true, align: AlignmentType.CENTER, shading: lightShading, width: 1600 }),
          cell("人工智能", { width: 2906 })
        ]
      })
    ]
  })
);

children.push(new Paragraph({ spacing: { before: 360, after: 0 }, children: [new TextRun({ text: "" })] }));

// 说明文字
children.push(
  new Paragraph({
    spacing: { before: 0, after: 240 },
    children: [
      new TextRun({
        text: "填写说明：本记录卡按照毕业论文写作各阶段提交节点，逐次记录每次提交时的主要工作内容，共五次。",
        font: "宋体", size: 21, italics: true, color: "595959"
      })
    ]
  })
);

// 五次记录主表
children.push(
  new Table({
    width: { size: totalWidth, type: WidthType.DXA },
    columnWidths: [900, 1400, 1000, 5006],
    rows: [
      // 表头
      new TableRow({
        tableHeader: true,
        children: [
          headerCell("提交\n次数", 900),
          headerCell("写作环节", 1400),
          headerCell("时　间", 1000),
          headerCell("主要工作内容", 5006)
        ]
      }),
      // 五条记录
      ...submissions.map(s => {
        const contentRuns = [];
        s.content.forEach((line, idx) => {
          contentRuns.push(
            new Paragraph({
              spacing: { before: idx === 0 ? 60 : 100, after: idx === s.content.length - 1 ? 60 : 0 },
              children: [new TextRun({ text: line, font: "宋体", size: 22 })]
            })
          );
        });

        return new TableRow({
          children: [
            new TableCell({
              borders, margins: cellMargin, verticalAlign: VerticalAlign.CENTER,
              width: { size: 900, type: WidthType.DXA },
              children: [new Paragraph({
                alignment: AlignmentType.CENTER,
                spacing: { before: 60, after: 60 },
                children: [new TextRun({ text: s.num, font: "宋体", size: 22, bold: true })]
              })]
            }),
            new TableCell({
              borders, margins: cellMargin, verticalAlign: VerticalAlign.CENTER,
              width: { size: 1400, type: WidthType.DXA },
              children: [new Paragraph({
                alignment: AlignmentType.CENTER,
                spacing: { before: 60, after: 60 },
                children: [new TextRun({ text: s.stage, font: "宋体", size: 22, bold: true })]
              })]
            }),
            new TableCell({
              borders, margins: cellMargin, verticalAlign: VerticalAlign.CENTER,
              width: { size: 1000, type: WidthType.DXA },
              children: [new Paragraph({
                alignment: AlignmentType.CENTER,
                spacing: { before: 60, after: 60 },
                children: [new TextRun({ text: s.date, font: "宋体", size: 20 })]
              })]
            }),
            new TableCell({
              borders, margins: cellMargin, verticalAlign: VerticalAlign.TOP,
              width: { size: 5006, type: WidthType.DXA },
              children: contentRuns
            })
          ]
        });
      })
    ]
  })
);

// 签名区
children.push(new Paragraph({ spacing: { before: 480, after: 0 }, children: [new TextRun({ text: "" })] }));

children.push(
  new Table({
    width: { size: totalWidth, type: WidthType.DXA },
    columnWidths: [2200, 2053, 2053, 2000],
    rows: [
      new TableRow({
        children: [
          cell("指导教师签字：", { bold: true, shading: lightShading, width: 2200 }),
          cell("", { width: 2053 }),
          cell("日期：", { bold: true, shading: lightShading, width: 2053 }),
          cell("", { width: 2000 })
        ]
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
  fs.writeFileSync("毕业论文写作记录卡.docx", buf);
  console.log("毕业论文写作记录卡.docx 已生成");
});
