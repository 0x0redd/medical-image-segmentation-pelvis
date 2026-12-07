/**
 * Build Rapport_Partie3_Segmentation_Bassin.docx (A4, ~2 pages, French).
 */
const fs = require("fs");
const path = require("path");
const {
  Document,
  Packer,
  Paragraph,
  TextRun,
  Table,
  TableRow,
  TableCell,
  ImageRun,
  HeadingLevel,
  AlignmentType,
  WidthType,
  BorderStyle,
  ShadingType,
  VerticalAlign,
  Header,
  Footer,
  PageNumber,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const OUT = path.join(ROOT, "Rapport_Partie3_Segmentation_Bassin.docx");

const A4_W = 11906;
const MARGIN = 720; // 0.5"
const CONTENT_W = A4_W - 2 * MARGIN;

const thin = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const borders = { top: thin, bottom: thin, left: thin, right: thin };
const noBorder = {
  style: BorderStyle.NONE,
  size: 0,
  color: "FFFFFF",
};
const noBorders = {
  top: noBorder,
  bottom: noBorder,
  left: noBorder,
  right: noBorder,
};

function p(text, opts = {}) {
  const {
    bold = false,
    italic = false,
    size = 20, // 10 pt
    after = 60,
    before = 0,
    align = AlignmentType.JUSTIFIED,
    color,
  } = opts;
  return new Paragraph({
    alignment: align,
    spacing: { before, after, line: 240 },
    children: [
      new TextRun({
        text,
        bold,
        italics: italic,
        size,
        font: "Calibri",
        color,
      }),
    ],
  });
}

function h2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    spacing: { before: 140, after: 60, line: 240 },
    children: [
      new TextRun({
        text,
        bold: true,
        size: 22,
        font: "Calibri",
        color: "1F4E79",
      }),
    ],
  });
}

function cell(text, opts = {}) {
  const {
    bold = false,
    width = 2000,
    fill,
    align = AlignmentType.LEFT,
    size = 16,
  } = opts;
  return new TableCell({
    borders,
    width: { size: width, type: WidthType.DXA },
    shading: fill
      ? { type: ShadingType.CLEAR, fill }
      : undefined,
    verticalAlign: VerticalAlign.CENTER,
    children: [
      new Paragraph({
        alignment: align,
        spacing: { before: 20, after: 20 },
        children: [
          new TextRun({
            text,
            bold,
            size,
            font: "Calibri",
          }),
        ],
      }),
    ],
  });
}

function metricTable() {
  const cols = [2200, 1600, 1600, 1600, 2000];
  const header = ["Modèle (anatomie)", "DSC", "HD95 moy.", "HD95 méd.", "ASSD"];
  const rows = [
    ["TotalSegmentator (total)", "0,934 ± 0,007", "1,58 ± 0,17", "1,67", "0,62 ± 0,06"],
    ["MedSAM (total)", "0,548 ± 0,070", "21,0 ± 4,0", "21,0", "4,80 ± 0,78"],
    ["FracSegNet anat. (total)*", "0,988 ± 0,003", "0,82 ± 0,05", "0,81", "0,48 ± 0,77"],
  ];
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: cols,
    rows: [
      new TableRow({
        children: header.map((h, i) =>
          cell(h, {
            bold: true,
            width: cols[i],
            fill: "D6E3F0",
            align: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
            size: 15,
          })
        ),
      }),
      ...rows.map(
        (r) =>
          new TableRow({
            children: r.map((v, i) =>
              cell(v, {
                width: cols[i],
                align: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
                size: 15,
                bold: i === 0,
              })
            ),
          })
      ),
    ],
  });
}

function modelTable() {
  const cols = [2400, CONTENT_W - 2400];
  const rows = [
    ["TotalSegmentator", "Baseline anatomique (Wasserthal 2023) ; 117 classes ; pas de fragments."],
    ["FracSegNet", "Cascade anatomie + fragments (Liu, Front. Med. 2025) — exigé par le brief."],
    ["MedSAM", "Modèle de fondation 2D à prompts (boîtes dérivées de TotalSegmentator)."],
    ["VISTA3D", "Fondation 3D MONAI/NVIDIA ; classes bassin 95/96/97 (hanches, sacrum)."],
    ["nnInteractive", "Segmentation 3D interactive (1 clic positif / centroïde de fragment GT)."],
  ];
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: cols,
    rows: [
      new TableRow({
        children: [
          cell("Modèle", { bold: true, width: cols[0], fill: "D6E3F0", size: 15 }),
          cell("Rôle / justification", {
            bold: true,
            width: cols[1],
            fill: "D6E3F0",
            size: 15,
          }),
        ],
      }),
      ...rows.map(
        ([m, j]) =>
          new TableRow({
            children: [
              cell(m, { bold: true, width: cols[0], size: 15 }),
              cell(j, { width: cols[1], size: 15 }),
            ],
          })
      ),
    ],
  });
}

function fig(buffer, widthPx, heightPx, caption) {
  const maxW = 520; // px at 96dpi-ish for docx
  const scale = Math.min(1, maxW / widthPx);
  const w = Math.round(widthPx * scale);
  const h = Math.round(heightPx * scale);
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 80, after: 40 },
      children: [
        new ImageRun({
          type: "png",
          data: buffer,
          transformation: { width: w, height: h },
          altText: { title: caption, description: caption, name: caption },
        }),
      ],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 0, after: 80 },
      children: [
        new TextRun({
          text: caption,
          italics: true,
          size: 16,
          font: "Calibri",
          color: "444444",
        }),
      ],
    }),
  ];
}

async function main() {
  const imgOverlay = fs.readFileSync(
    path.join(ROOT, "docs/images/slicer_overlays_case.png")
  );
  const imgMulti = fs.readFileSync(
    path.join(ROOT, "docs/images/slicer_multiview_case.png")
  );

  // Approximate natural sizes from typical Slicer screenshots (~1600x900-ish).
  // Keep figures compact for 2 pages.
  const doc = new Document({
    styles: {
      default: {
        document: {
          styles: [
            {
              id: "Normal",
              run: { font: "Calibri", size: 20 },
              paragraph: { spacing: { after: 60, line: 240 } },
            },
          ],
        },
        heading2: {
          run: { font: "Calibri", size: 22, bold: true, color: "1F4E79" },
          paragraph: { spacing: { before: 140, after: 60 }, keepNext: true },
        },
        title: {
          run: { font: "Calibri", size: 28, bold: true, color: "1F4E79" },
          paragraph: { spacing: { before: 0, after: 60 }, keepNext: true },
        },
      },
    },
    sections: [
      {
        properties: {
          page: {
            size: { width: A4_W, height: 16838 },
            margin: {
              top: 650,
              bottom: 650,
              left: MARGIN,
              right: MARGIN,
            },
          },
        },
        headers: {
          default: new Header({
            children: [
              new Paragraph({
                alignment: AlignmentType.RIGHT,
                children: [
                  new TextRun({
                    text: "Test technique — Stage recherche en imagerie médicale",
                    size: 14,
                    italics: true,
                    font: "Calibri",
                    color: "666666",
                  }),
                ],
              }),
            ],
          }),
        },
        footers: {
          default: new Footer({
            children: [
              new Paragraph({
                alignment: AlignmentType.CENTER,
                children: [
                  new TextRun({
                    text: "Page ",
                    size: 14,
                    font: "Calibri",
                    color: "666666",
                  }),
                  new TextRun({
                    children: [PageNumber.CURRENT],
                    size: 14,
                    font: "Calibri",
                    color: "666666",
                  }),
                  new TextRun({
                    text: " / ",
                    size: 14,
                    font: "Calibri",
                    color: "666666",
                  }),
                  new TextRun({
                    children: [PageNumber.TOTAL_PAGES],
                    size: 14,
                    font: "Calibri",
                    color: "666666",
                  }),
                ],
              }),
            ],
          }),
        },
        children: [
          new Paragraph({
            heading: HeadingLevel.TITLE,
            spacing: { before: 0, after: 40 },
            children: [
              new TextRun({
                text: "Partie 3 — Segmentation automatique du bassin",
                bold: true,
                size: 28,
                font: "Calibri",
                color: "1F4E79",
              }),
            ],
          }),
          p(
            "Othmane Ferrah · PENGWIN Task 1, cas publics 001–005 (.mha) · inférence seule, sans réentraînement · Dell Precision 5570, RTX A2000 8 Go (CUDA 12.4).",
            { size: 16, italic: true, after: 80, align: AlignmentType.LEFT }
          ),

          h2("1. Exploration"),
          p(
            "Les volumes CT et les masques vérité terrain (VT) sont chargés avec SimpleITK, contrôlés pour la cohérence géométrique (taille, spacing, orientation), puis réorientés en LPS. Les labels PENGWIN séparent le sacrum (1–10), l’os iliaque gauche (11–20) et droit (21–30) en fragments. Des coupes orthogonales, projections coronales et rendus 3D (VTK) visualisent la VT ; l’inspection comparative des prédictions multi-modèles est réalisée dans 3D Slicer (vues axiale / coronale / sagittale + surface 3D). La littérature (revue locale ; Liu et al., Front. Med. 2025) indique que la segmentation anatomique du bassin en CT est quasi résolue (Dice ~0,98–0,99), le défi restant étant la séparation des fragments de fracture.",
            { size: 19, after: 40 }
          ),

          h2("2. Inférence (modèles publiés, sans réentraînement)"),
          p(
            "Outre TotalSegmentator et FracSegNet demandés, trois modèles de fondation / interactifs justifient le brief (« MONAI, fondation, autres ») :",
            { size: 19, after: 40 }
          ),
          modelTable(),
          p(
            "Les cas 001–005 appartiennent au train public PENGWIN : les scores FracSegNet sont donc optimistes (fuite d’entraînement). La comparaison anatomique la plus équitable oppose TotalSegmentator à MedSAM (et VISTA3D en mode automatique).",
            { size: 18, after: 60, italic: true }
          ),

          h2("3. Évaluation (métriques justifiées)"),
          p(
            "Protocole aligné sur Liu et al. (Front. Med. 2025, §4.2) et PENGWIN : DSC, HD95 (moyenne et médiane), ASSD pour l’anatomie ; pour les fragments, LDSC dans un voisinage de 10 mm autour de la surface de contact de fracture, IoU par fragment après appariement glouton, et rappel à IoU > 0,5. Pour TotalSegmentator, le sacrum PENGWIN inclut S1 : on fusionne sacrum + vertebrae_S1. Avec n = 5, aucun test d’inférence n’est interprété. La médiane HD95 est préférée à la moyenne lorsqu’un îlot faux positif distant gonfle cette dernière.",
            { size: 19, after: 40 }
          ),
          metricTable(),
          p(
            "*FracSegNet anatomique avec clamp post-traitement (voxels hors masque osseux mis à zéro). Fragments (FSN, n=24) : DSC 0,959 · LDSC 0,904 · IoU fragments 0,841 · rappel 89 %. Temps / cas (A2000) : TS ~2–3 min ; FSN ~5–8 min ; MedSAM ~5–10 min ; VISTA3D < 1 min ; nnInteractive ~15–25 s.",
            { size: 15, after: 60, italic: true }
          ),

          h2("4. Analyse qualitative — réussites et échecs"),
          p(
            "La figure ci-dessous montre dans 3D Slicer la superposition de plusieurs sorties (TotalSegmentator en jaune, FracSegNet, MedSAM, VISTA3D, VT). L’anatomie osseuse globale est bien capturée, tandis que les désaccords apparaissent aux bords corticaux et sur les fragments déplacés.",
            { size: 19, after: 40 }
          ),
          ...fig(
            imgOverlay,
            1280,
            720,
            "Fig. 1 — Inspection multi-modèles dans 3D Slicer (coupes + rendu 3D)."
          ),
          ...fig(
            imgMulti,
            1100,
            700,
            "Fig. 2 — Vue 3D Slicer : VT / prédictions sur bassin fracturé (cas représentatif)."
          ),
          p(
            "Classement ad hoc FracSegNet score = DSC + LDSC − 0,01×HD95 (critère de sélection visuelle, non officiel PENGWIN). Succès : cas 004 (score 1,854). Échec : cas 002 (score 0,805) — (i) fragment sacré ~21 mL non séparé du fragment principal (~53 % fusionné ; peu de déplacement) ; (ii) hanche droite : volume proche mais HD95 ≈ 251 mm dû à un îlot faux positif distant ; (iii) hanche gauche non fracturée en VT mais faux fragment secondaire (~2,6 mL).",
            { size: 19, after: 60 }
          ),

          h2("Conclusion"),
          p(
            "Pour extraire rapidement sacrum et os iliaques : TotalSegmentator (DSC total ~0,93 avec S1 fusionné). Pour scinder fragments principal / secondaires : FracSegNet reste la seule pile publiée testée ici qui le fait, avec de très bons chiffres sur 001–005 mais une fuite train à garder en tête. MedSAM en zero-shot 2D reste insuffisant sur le bassin (DSC total ~0,55). VISTA3D fournit une baseline fondation 3D MONAI ; nnInteractive ouvre une voie de correction interactive des fragments ambigus, cohérente avec les orientations PENGWIN. Au total, l’anatomie est fiable hors-domaine ; la séparation fine des fragments reste le point critique clinique.",
            { size: 19, after: 40 }
          ),
          p(
            "Références clés : Liu et al., Front. Med. 2025 (FracSegNet, métriques) ; Wasserthal et al., Radiol. AI 2023 (TotalSegmentator) ; Ma et al., Nat. Commun. 2024 (MedSAM) ; He et al., CVPR 2025 (VISTA3D) ; Isensee et al., 2025 (nnInteractive) ; PENGWIN Zenodo 10.5281/zenodo.10927452.",
            { size: 14, italic: true, after: 0 }
          ),
        ],
      },
    ],
  });

  const buffer = await Packer.toBuffer(doc);
  fs.writeFileSync(OUT, buffer);
  console.log("Wrote", OUT, `(${buffer.length} bytes)`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
