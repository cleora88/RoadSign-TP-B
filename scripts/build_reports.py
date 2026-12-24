"""Generate measured French client reports; never calls model inference."""
import html
import sys
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.graphics.shapes import Drawing, Rect, Line, Polygon, String
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                               Image, PageBreak, KeepTogether)
from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from roadsign.common import ROOT, load, save

OUT = ROOT/'deliverables'
FIG = ROOT/'output/figures'
LOGO = ROOT/'assets/UIR_logo.png'
normal, bold = Path('C:/Windows/Fonts/arial.ttf'), Path('C:/Windows/Fonts/arialbd.ttf')
if not normal.exists():
    from matplotlib import font_manager
    normal = Path(font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans')))
    bold = Path(font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans', weight='bold')))
pdfmetrics.registerFont(TTFont('Arial', str(normal)))
pdfmetrics.registerFont(TTFont('Arial-Bold', str(bold)))
pdfmetrics.registerFontFamily('Arial', normal='Arial', bold='Arial-Bold', italic='Arial', boldItalic='Arial-Bold')
STYLES = getSampleStyleSheet()
STYLES.add(ParagraphStyle(name='Body', fontName='Arial', fontSize=9.2, leading=13, spaceAfter=7, textColor=colors.HexColor('#322D39')))
STYLES.add(ParagraphStyle(name='Heading', fontName='Arial-Bold', fontSize=17, leading=21, spaceAfter=12, textColor=colors.HexColor('#52213F')))
STYLES.add(ParagraphStyle(name='Subheading', fontName='Arial-Bold', fontSize=11, leading=15, spaceBefore=8, spaceAfter=6, textColor=colors.HexColor('#833656')))
STYLES.add(ParagraphStyle(name='Cell', fontName='Arial', fontSize=8, leading=10.5))
STYLES.add(ParagraphStyle(name='Caption', fontName='Arial', fontSize=7.8, leading=10, spaceAfter=8, textColor=colors.HexColor('#526776')))


def p(text, style='Body'):
    return Paragraph(text, STYLES[style])


def table(headers, values, widths=None):
    cells = [[p(html.escape(str(v)), 'Cell') for v in row] for row in [headers]+values]
    t = Table(cells, colWidths=widths, repeatRows=1, hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#F3E4D5')),
                           ('FONTNAME', (0, 0), (-1, 0), 'Arial-Bold'),
                           ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                           ('LINEBELOW', (0, 0), (-1, 0), .6, colors.HexColor('#32758C')),
                           ('LINEBELOW', (0, 1), (-1, -1), .25, colors.HexColor('#CBD7DC')),
                           ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 6)]))
    return t


def image(path, width=500, maxheight=250):
    with PILImage.open(path) as im:
        w, h = im.size
    scale = min(width/w, maxheight/h)
    return Image(str(path), w*scale, h*scale, hAlign='CENTER')


def diagram():
    drawing = Drawing(500, 85)
    widths = [66, 100, 64, 126, 84]
    labels = [('Image', 'RGB'), ('Détecteur', 'YOLO / Faster'), ('IoU', 'NMS'), ('Crops + CNN', '43 logits -> softmax'), ('JSON', 'Image annotée')]
    x = 0
    for index, (width, lines) in enumerate(zip(widths, labels)):
        drawing.add(Rect(x, 18, width, 50, fillColor=colors.HexColor('#EDF4F6'), strokeColor=colors.HexColor('#32758C'), strokeWidth=.6))
        for j, text in enumerate(lines):
            drawing.add(String(x+width/2, 48-j*15, text, fontName='Arial', fontSize=8, textAnchor='middle', fillColor=colors.HexColor('#52213F')))
        x += width
        if index < 4:
            drawing.add(Line(x, 43, x+15, 43, strokeColor=colors.HexColor('#32758C')))
            drawing.add(Polygon([x+15, 43, x+10, 46, x+10, 40], fillColor=colors.HexColor('#32758C'), strokeColor=None))
            x += 15
    return drawing


def header(canvas, doc):
    canvas.saveState()
    w, h = A4
    with PILImage.open(LOGO) as im:
        ratio = im.height/im.width
    canvas.drawImage(str(LOGO), 45, h-60, width=72, height=72*ratio, mask='auto')
    canvas.setFont('Arial', 8)
    canvas.setFillColor(colors.HexColor('#663050'))
    canvas.drawRightString(w-45, h-39, 'RoadSign | Vision par ordinateur avancée | 2026-2027')
    canvas.setStrokeColor(colors.HexColor('#BB914D'))
    canvas.line(45, h-73, w-45, h-73)
    canvas.setFont('Arial', 7.5)
    canvas.setFillColor(colors.HexColor('#65304A'))
    canvas.drawString(45, 41, 'Dépôt du groupe TP B   /   github.com/cleora88/RoadSign-TP-B')
    canvas.linkURL('https://github.com/cleora88/RoadSign-TP-B',(45,39,275,49),relative=0)
    if doc.page == 1:
        canvas.drawRightString(w-45, 41, 'Source du code, des modèles et des mesures : RoadSign (lien)')
        canvas.linkURL('https://github.com/cleora88/RoadSign-TP-A',(w-264,39,w-45,49),relative=0)
    canvas.drawString(45, 27, 'Zouhair Eouichak | Malak Bartal | Aymane El Youssi | TP B | UIR')
    canvas.drawRightString(w-45, 27, f'{doc.page}')
    canvas.restoreState()


def document(filename, pages):
    story = []
    for i, page in enumerate(pages):
        if i:
            story.append(PageBreak())
        story.extend(page)
    path = OUT/filename
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=45, rightMargin=45,
                      topMargin=91, bottomMargin=45, title=filename.removesuffix('.pdf'),
                      author='Zouhair Eouichak, Malak Bartal, Aymane El Youssi').build(story, onFirstPage=header, onLaterPages=header)
    count = len(PdfReader(path).pages)
    if count != len(pages):
        raise RuntimeError(f'{filename}: expected {len(pages)} pages, got {count}; repair layout')
    return path


def main():
    OUT.mkdir(exist_ok=True)
    frozen = load(ROOT/'results/evaluation/frozen.json')
    final = load(ROOT/'results/evaluation/final_report.json')
    validation = load(ROOT/'results/evaluation/validation.json')
    baseline = load(ROOT/'results/evaluation/baseline.json')
    bench = load(ROOT/'results/evaluation/benchmark.json')
    errors = load(ROOT/'results/evaluation/error_analysis.json')
    audit = load(ROOT/'data/manifests/audit.json')
    env = load(ROOT/'environment.json')
    family, classifier = frozen['recommended_detector'], frozen['recommended_classifier']
    cls = final['classification'][classifier]
    det = final['detection'][family]
    pipe = final['pipeline'][family]
    speed = bench['results'][family]
    configs = {p.parent.name: load(p) for p in (ROOT/'results/classification').glob('*/complete.json')}
    detector_configs = {name: load(ROOT/f'results/detection/{name}/complete.json') for name in ['yolo', 'faster']}
    selected_mb = (configs[classifier]['checkpoint_bytes']+detector_configs[family]['checkpoint_bytes'])/1e6
    layers = load(ROOT/'results/classification/layers.json')
    parameters = sum(row['parameters'] for row in layers)
    fmt = lambda x: f'{x:.3f}'
    comparison = [[name, f"{c['optimizer']} / {c['lr']}", c['dropout'], fmt(c['best_validation_macro_f1']), c['epochs']]
                  for name, c in sorted(configs.items())]
    layer_values = [[r['layer'], ' x '.join(map(str, r['shape'])), f"{r['parameters']:,}"] for r in layers]
    detector_values = [[name, fmt(final['detection'][name]['ap']['map_50']), fmt(final['detection'][name]['ap']['map']),
                        fmt(final['detection'][name]['fixed']['precision']), fmt(final['detection'][name]['fixed']['recall'])]
                       for name in ['yolo', 'faster']]
    threshold_values = [[name, c['nms'], c['confidence'], c['pipeline_confidence']] for name, c in frozen['detectors'].items()]
    stat = lambda ok: 'Atteint' if ok else 'Non atteint'
    stress = load(ROOT/'results/evaluation/robustness_validation.json')
    conditions = {'original':'Original', 'brightness_065':'Luminosité × 0,65', 'brightness_035':'Luminosité × 0,35', 'contrast_050':'Contraste × 0,50', 'blur_2px':'Flou gaussien, rayon 2 px'}
    stress_rows = [[label,m['tp'],m['fp'],m['fn'],fmt(m['precision']),fmt(m['recall']),fmt(m['f1'])] for key,label in conditions.items() for m in [stress['metrics'][key]]]
    conformity = [
        ['EF1', 'Audit, conversion, groupes, fichiers rejouables', 'Atteint', 'data/manifests; data-audit.md'],
        ['EF2', 'CNN zéro / MobileNet; 43 classes, métriques', 'Atteint', 'classification/*; matrices et CSV'],
        ['EF3', 'YOLO et Faster R-CNN entraînés 40 époques', 'Atteint', 'detection/*; final_report.json'],
        ['EF4', '300/300 JSON avec liste de panneaux et nombre par image', 'Atteint', 'output/test_json (300 fichiers)'],
        ['EF5', 'Commande image + annotation + JSON', 'Atteint', 'scripts/demo.py; output/demo'],
        ['ENF1', f"F1={fmt(cls['macro_f1'])} (>=.90); AP50 localisation={fmt(det['ap']['map_50'])} (>=.80); R={fmt(det['fixed']['recall'])} (>=.80)", stat(cls['macro_f1'] >= .9 and det['ap']['map_50'] >= .8 and det['fixed']['recall'] >= .8), 'final_report.json'],
        ['ENF2', f"Pipeline {speed['pipeline_mean_ms']:.2f} ms (<=50), GPU portable", 'Atteint local' if speed['pipeline_mean_ms'] <= 50 else 'Non atteint local', 'benchmark.json; embarqué non mesuré'],
        ['ENF3', f'{selected_mb:.2f} Mo combinés (<=50)', stat(selected_mb <= 50), 'checkpoints; complete.json'],
        ['ENF4', 'Taille et lumière sur test. Validation : 5 conditions, 100 scènes chacune. Rappel de 0,658 à 0,897.', 'Atteint (étude)', 'p. 8-9 et robustness_validation.json'],
        ['ENF5', 'Test réservé, choix gelés, prédictions stockées', 'Atteint protocole', 'frozen.json + FINAL_TEST.lock; groupes heuristiques'],
        ['ENF6', 'Code, versions, graines, splits, poids', 'Atteint', 'README; lock; poids; scripts'],
    ]
    save(OUT/'conformity.json', conformity)
    pages = []
    pages.append([
        p('RoadSign  /  Quel modèle pour le prototype ?', 'Heading'),
        p('Projet d’ingénierie | Université Internationale de Rabat<br/><b>Zouhair Eouichak | Malak Bartal | Aymane El Youssi - TP B</b><br/>Pr. Najlae Boulajoul | Année 2026-2027'),
        p('Décision proposée', 'Subheading'),
        p(f"Nous recommandons <b>YOLOv8n et SignCNN</b> pour le prototype. Sur les 361 panneaux du test, la chaîne en localise et reconnaît 331. Elle produit 15 fausses alertes et manque 30 panneaux. Le fichier JSON indique la position, le type et le score de chaque détection."),
        table(['Indicateur mesuré', 'Valeur'], [
            ['Classification : exactitude / F1 macro', f"{fmt(cls['accuracy'])} / {fmt(cls['macro_f1'])}"],
            ['Localisation : AP50 / mAP50:95 / rappel', f"{fmt(det['ap']['map_50'])} / {fmt(det['ap']['map'])} / {fmt(det['fixed']['recall'])}"],
            ['Chaîne 43 types : AP50 / précision / rappel', f"{fmt(pipe['ap']['map_50'])} / {fmt(pipe['fixed']['precision'])} / {fmt(pipe['fixed']['recall'])}"],
            ['Latence moyenne / débit local après préchauffage', f"{speed['pipeline_mean_ms']:.2f} ms / {speed['pipeline_fps']:.2f} images/s"],
            ['Poids déployés combinés', f'{selected_mb:.2f} Mo décimaux']], [300, 200]),
        p('Conditions et limites', 'Subheading'),
        p('Mesures de vitesse sur RTX 4070 Laptop GPU, lot 1, hors chargement disque et initialisation. Le débit ne constitue pas une validation sur une carte embarquée. Les petits panneaux, les confusions de types et la faible représentation de certaines conditions limitent la généralisation. Aucun usage de sécurité en conduite réelle n’est validé.'),
        p('Les objectifs chiffrés sont des propositions d’ingénierie. Les mesures, les limites et les preuves de conformité sont détaillées dans les sections suivantes.'),
    ])
    pages.append([
        p('2. Séparer les scènes et les vignettes', 'Heading'),
        table(['Jeu', 'Rôle', 'Train', 'Validation', 'Test réservé'], [
            ['GTSDB', 'Localisation', 500, 100, 300], ['GTSRB', 'Classification', '31 379', '7 830', '12 630']], [70, 120, 95, 105, 110]),
        p('Les vignettes GTSRB d’un même panneau restent dans le même groupe (classe + piste). Les doublons exacts fusionnent les groupes. GTSDB est groupé par blocs de 20 scènes, fusionnés par doublons exacts et similarité de différence-hash. La graine est 2026. Les groupes et les empreintes de pixels sont disjoints entre train et validation; les découpages sont rejouables.'),
        p('Un doublon d’annotation a été trouvé dans 00340.ppm et retiré du manifeste de travail. Les sources brutes sont conservées. Il reste 851 boîtes de train officiel GTSDB et 94 scènes vides. Les 39 209 vignettes de train officiel GTSRB sont conservées. Parmi les boîtes GTSDB, 299 ont un petit côté inférieur à 32 pixels.'),
        image(FIG/'data_analysis.png', maxheight=190),
        p('Répartition des classes et tailles calculées uniquement à partir des données officielles d’entraînement.', 'Caption'),
        p('Le train et la validation GTSRB couvrent 43 classes; la validation GTSDB en couvre 30. Les 13 types absents n’ont pas de mesure de rappel de validation par type. Les détecteurs localisent une classe « panneau »; la reconnaissance des 43 types est évaluée séparément. La similarité des scènes reste une heuristique, pas une preuve exhaustive d’absence de fuite.'),
        p('Les noms/rôles des archives et leurs tailles HTTP ont été vérifiés auprès des archives ERDA. Les SHA-256 locaux sont enregistrés; aucune empreinte SHA-256 publiée par le fournisseur n’était disponible sur les pages inspectées. Les ROI sont converties d’extrémités inclusives en xyxy à bornes supérieures exclusives.'),
    ])
    pages.append([
        p('3. Du premier pixel à la liste des panneaux', 'Heading'),
        diagram(),
        table(['Composant', 'Choix et justification'], [
            ['Baseline sans apprentissage', 'Seuils HSV rouge/bleu/jaune, fermeture 3x3, contours, géométrie et NMS. Référence reproductible avant DL.'],
            ['CNN personnalisé', 'Trois blocs convolution/BN/ReLU/pooling. Entrée 64x64, tête compacte; entraînement depuis zéro.'],
            ['Transfert', 'MobileNetV3 Small ImageNet, dernière couche remplacée; toutes les couches ajustées. Architecture légère.'],
            ['Un étage', 'YOLOv8n initialisé sur COCO; détection directe à plusieurs échelles.'],
            ['Deux étages', 'Faster R-CNN MobileNetV3 Large FPN initialisé sur COCO; propositions puis classification/régression.'],
            ['Sortie', 'Liste des panneaux : boîte xyxy, identifiant, nom, score détecteur, score classifieur, produit des scores, compteur.']], [125, 375]),
        p('Une classe de localisation réduit le besoin de boîtes par type rare dans GTSDB. Le classifieur GTSRB fournit le type. Ce choix impose un risque de changement de domaine entre vignettes du jeu de reconnaissance et recadrages du détecteur; la mesure de la chaîne complète le rend visible.'),
        p('Les deux détecteurs utilisent les mêmes 500 scènes d’apprentissage et 100 de validation, une taille maximale de 640 pixels et 40 époques. YOLO applique un letterbox; Faster R-CNN une mise à l’échelle isotrope et un padding interne. Les lots et augmentations diffèrent selon la famille; il ne s’agit pas d’une comparaison à coût de calcul identique.'),
        p('Les initialisations de transfert proviennent des poids publics ImageNet/COCO. Les configurations, les découpages, les historiques et les poids adaptés aux données du projet sont livrés pour reproduire les expériences.'),
    ])
    pages.append([
        p('4. Vérification des dimensions du CNN', 'Heading'),
        p('Pour une convolution/pooling : Hsortie = floor((Hentrée + 2P - D(K-1) - 1)/S + 1). Une convolution K=3, P=1, S=1 conserve H; chaque pooling K=2, S=2 le divise par deux. La même formule s’applique à la largeur.'),
        table(['Couche', 'Sortie hors lot', 'Paramètres appris'], layer_values, [265, 105, 130]),
        p(f'<b>Total manuel : {parameters:,} paramètres</b>, égal au comptage PyTorch. Conv sans biais : Cout x Cin x K². BatchNorm : 2 x Cout (gamma/bêta); les moyennes/variances courantes sont des buffers. Dense : Nin x Nout + Nout.'),
        p('La dernière couche produit 43 logits. CrossEntropyLoss combine log-softmax et vraisemblance négative : ajouter un softmax avant la perte serait incorrect. À l’inférence seulement, le softmax fournit un score; ce score n’est pas une probabilité calibrée de fiabilité en conduite.'),
        p('Les tests vérifient les dimensions de sortie et le total manuel. ReLU évite la saturation positive, BatchNorm stabilise les activations, le pooling réduit le coût; dropout est étudié séparément. Les entrées sont normalisées avec les constantes ImageNet pour garder un même prétraitement dans la comparaison.'),
        image(FIG/'confusion_report.png', maxheight=185),
        p('Matrice de confusion du CNN retenu sur le test GTSRB, normalisée par classe. Repères d’axes espacés pour la lecture; les 43 lignes/colonnes complètes sont livrées en CSV et en figure détaillée.', 'Caption'),
    ])
    pages.append([
        p('5. Quel classifieur généralise le mieux ?', 'Heading'),
        table(['Expérience', 'Optimiseur / LR', 'Dropout', 'F1 val.', 'Époques'], comparison, [120, 140, 65, 85, 90]),
        p('Chaque expérience repart de la graine 2026, utilise les mêmes données et 30 époques, lot 256, scheduler cosinus et weight decay 10^-4. Pour les CNN, seul le facteur annoncé varie : AdamW/SGD, LR ou dropout. MobileNet conserve son dropout natif 0,2; l’architecture et l’initialisation diffèrent volontairement pour le transfert.'),
        image(FIG/'learning_curves.png', maxheight=170),
        table(['Comparaison test gelée', 'Exactitude', 'F1 macro'], [[name, fmt(m['accuracy']), fmt(m['macro_f1'])] for name, m in final['classification'].items()], [260, 120, 120]),
        p('Le CNN de base est retenu par F1 macro de validation. L’expérience SGD à LR inchangé sous-apprend dans ce budget; cela ne prouve pas une infériorité générale de SGD. Sans dropout, l’écart train/validation indique davantage de surapprentissage. MobileNet atteint un train presque parfait mais généralise moins bien sous ce prétraitement 64x64 et ce budget. Les matrices 43x43, précision/rappel/F1 par classe et historiques complets sont livrés séparément.'),
        p('Les paramètres du classifieur sont restés fixes après le test. Un seul seed a été mesuré; les écarts n’ont pas d’intervalle de confiance multi-seeds.'),
    ])
    pages.append([
        p('6. Localisation en une ou deux étapes', 'Heading'),
        p(f"Baseline classique sur validation : AP50={fmt(baseline['ap']['map_50'])}, précision={fmt(baseline['fixed']['precision'])}, rappel={fmt(baseline['fixed']['recall'])}; CPU {baseline['mean_cpu_ms']:.2f} ms/image. Les couleurs seules confondent enseignes, véhicules et panneaux et manquent les signes peu contrastés."),
        table(['Test officiel', 'AP50', 'mAP50:95', 'Précision', 'Rappel'], detector_values, [100, 100, 100, 100, 100]),
        p('AP50: IoU 0,50; mAP50:95: moyenne aux IoU 0,50:0,05:0,95, calculée par TorchMetrics/pycocotools avec au plus 100 détections après NMS. Les précisions/rappels fixes sont calculés séparément aux seuils gelés avec appariement un-à-un, par score décroissant; doublons, mauvais types et fausses alertes sur scènes vides comptent comme erreurs.'),
        p('Le test GTSDB contient 38 types annotés sur les 43 possibles. La moyenne COCO de la chaîne utilise les classes avec vérité terrain; les types absents ne sont pas des AP nulles. Le calcul fixe précision/rappel compte toutes les fausses prédictions, y compris des types absents.'),
        table(['Détecteur', 'IoU NMS', 'Confiance détecteur', 'Score combiné métier'], threshold_values, [110, 100, 145, 145]),
        p('Les seuils ont été choisis sur validation par F1; le détecteur recommandé maximise l’AP50 de validation de la chaîne 43 types. L’AP conserve les prédictions de faible confiance (>=0,001) pour balayer les scores; la sortie métier applique les seuils fixes. On ne confond donc pas AP et performance à un point d’exploitation.'),
        p('IoU et NMS sont implémentés dans src/roadsign/boxes.py. NMS supprime une boîte si son IoU est strictement supérieur au seuil avec une boîte mieux notée. Les tests couvrent intersections connues, boîtes disjointes/dégénérées, égalités de score, classes et entrées invalides.'),
        p('YOLO : SGD LR 0,01, lot 16, rotations ±5°, translation 5%, scale 20%, mosaic 0,5 sans miroir. Faster R-CNN : SGD LR 0,005, momentum 0,9, lot 4, variations de luminosité; LR divisé à 60% et 85% des époques. Les meilleurs checkpoints sont sélectionnés sur validation, avec des critères documentés propres aux bibliothèques.'),
    ])
    pages.append([
        p('7. Coût du traitement par image', 'Heading'),
        table(['Chaîne 43 types au test', 'AP50', 'mAP50:95', 'Précision', 'Rappel'], [[name, fmt(m['ap']['map_50']), fmt(m['ap']['map']), fmt(m['fixed']['precision']), fmt(m['fixed']['recall'])] for name, m in final['pipeline'].items()], [100, 100, 100, 100, 100]),
        table(['Modèle', 'Paramètres', 'Poids (Mo)', 'Pipeline ms', 'FPS'], [[name, f"{detector_configs[name]['parameters']:,}", f"{detector_configs[name]['checkpoint_bytes']/1e6:.2f}", f"{bench['results'][name]['pipeline_mean_ms']:.2f}", f"{bench['results'][name]['pipeline_fps']:.2f}"] for name in ['yolo', 'faster']], [110, 110, 90, 100, 90]),
        p(f"Classifieur retenu : {configs[classifier]['parameters']:,} paramètres, {configs[classifier]['checkpoint_bytes']/1e6:.2f} Mo. Poids combinés recommandés : {selected_mb:.2f} Mo. Le score combiné est le produit des scores détecteur/classifieur; sa calibration n’a pas été étudiée."),
        image(ROOT/'output/demo/annotated.png', maxheight=205),
        p('Exemple de démonstration sur une scène tenue à l’écart de l’apprentissage. Le JSON et l’entrée originale sont livrés avec cette image.', 'Caption'),
        p(f"Vitesse : {env['gpu']}; 10 images de préchauffage puis les 100 scènes de validation, lot 1, synchronisation CUDA. Le temps inclut resize, transfert, inférence, NMS et classification des crops; il exclut disque et chargement des modèles. P95 recommandé : {speed['pipeline_p95_ms']:.2f} ms. Détecteurs FP32 et classifieur AMP FP16. Démarrage à froid et carte embarquée non mesurés."),
    ])
    robustness = [[name, v['images'], v['targets'], v['fixed']['fp'], fmt(v['fixed']['precision']),
                   fmt(v['fixed']['recall']) if v['targets'] else 'N/A'] for name, v in pipe['robustness'].items()]
    examples = errors['examples']
    pages.append([
        p('8. Dans quelles scènes perd-on des panneaux ?', 'Heading'),
        table(['Sous-ensemble de scènes', 'Images', 'Panneaux', 'FP', 'Précision', 'Rappel'], robustness, [180, 60, 70, 50, 70, 70]),
        p('Petits objets : scènes contenant au moins un panneau de petit côté <32 px; grands objets : toutes les boîtes >=32 px. Luminosité sombre : moyenne RGB <75/255. Les scènes et toutes leurs annotations sont conservées par sous-ensemble, afin d’éviter de compter comme erreurs les objets simplement retirés d’un filtre. Les sous-ensembles peuvent se recouvrir; aucune causalité météo n’est déduite.'),
        image(FIG/'error_causes.png', maxheight=150),
        image(ROOT/examples[0]['figure'], maxheight=155),
        p(f"Exemple {examples[0]['image']} : {', '.join(examples[0]['causes'])}. Cyan : vérité terrain; vert : prédiction. Les faux négatifs et faux positifs sont des événements distincts; une erreur de type peut produire les deux. Les autres exemples sont dans output/figures et error_analysis.json.", 'Caption'),
        p('La taxonomie sépare absence de détection, localisation imprécise, mauvais type, rejet par seuil et arrière-plan. Le sous-ensemble sombre ne contient qu’une scène : il ne permet pas de conclure sur la généralisation à la nuit/météo. Le rappel des scènes sans vérité terrain est non défini (N/A). Aucun réglage n’a été fait après cette analyse du test.'),
    ])
    pages.append([
        p('9. Vérification des exigences du client', 'Heading'),
        p('Statuts fondés sur les preuves livrées. Les seuils métier sont des propositions initiales; une validation formelle par l’enseignante ou le client reste extérieure à ce travail.'),
        table(['ID', 'Valeur ou preuve / objectif', 'Statut', 'Référence'], conformity, [45, 245, 90, 120]),
        p('ENF4. Effet de la lumière, du contraste et du flou sur la chaîne complète', 'Subheading'),
        p('Les mêmes 100 scènes de validation (155 panneaux) sont évaluées cinq fois avec les poids et seuils gelés. Chaque transformation PIL est appliquée séparément à l’original. Une prédiction correcte exige la bonne classe, une IoU ≥ 0,50 et un score combiné ≥ 0,40.'),
        table(['Condition', 'VP', 'FP', 'FN', 'Précision', 'Rappel', 'F1'], stress_rows, [152,42,42,42,80,72,70]),
        p('Avec le flou, 53 panneaux échappent au système contre 16 sur les originaux. Le rappel perd 23,9 points. Un contrôle de netteté serait à étudier sur de nouveaux trajets. L’étude remplit ENF4 en documentant les écarts. Elle ne certifie ni la conduite de nuit ni un niveau minimal de robustesse. Les 500 vues proviennent de 100 scènes, sans réutilisation du test officiel.'),

    ])
    pages.append([
        p('10. Reproduire la démonstration et préparer la suite', 'Heading'),
        p('Ce qui est démontré', 'Subheading'),
        p('Deux classifieurs sont comparés au test après sélection sur validation; deux familles de détecteurs sont entraînées et évaluées sous un même découpage. La chaîne livre des sorties exploitables et des métriques qui distinguent localisation et reconnaissance. Les poids, configurations, historiques, découpages et prédictions sont conservés.'),
        p('Limites', 'Subheading'),
        p('Un seul seed; budgets limités à 30/40 époques; pas de recherche exhaustive d’hyperparamètres. La validation GTSDB ne couvre pas 13 types rares et le regroupement de scènes n’est pas garanti exhaustif. Cache RAM YOLO et kernels GPU peuvent empêcher une reproduction bit à bit malgré la graine fixée. Les scores ne sont pas calibrés. Ni vidéo temporelle, ni caméra marocaine, ni carte embarquée, ni fonctionnement de sécurité ne sont validés.'),
        p('Rejouer et démontrer', 'Subheading'),
        p('Créer .venv, installer les roues CUDA officielles puis requirements.txt; versions exactes dans requirements-lock.txt. Préparer les données et exécuter les tests selon README.md. scripts/run_all.py orchestre la chaîne et réutilise les étapes achevées. Le verrou interdit un nouveau test sur une configuration différente. La remise en page n’utilise que les prédictions sauvegardées.'),
        p('Commande PowerShell de démonstration depuis la racine :<br/><b>.venv/Scripts/python.exe scripts/demo.py `<br/> --image output/demo/input.png `<br/> --output output/demo_run</b>'),
        p('Avant production : mesurer sur la carte cible, collecter des données représentatives avec consentement/licence, isoler un nouveau test par trajet/caméra et répéter plusieurs graines. Toute modification informée par les résultats actuels devra être validée sur un nouveau test indépendant.'),
        p('Références', 'Subheading'),
        p('Houben et al. (2013), Detection of Traffic Signs in Real-World Images: The German Traffic Sign Detection Benchmark, IJCNN. Stallkamp et al. (2011/2012), GTSRB et Man vs. Computer, IJCNN / Neural Networks. Archives ERDA officielles : liens dans docs/data-sources.md. Documentation des API : docs.ultralytics.com/modes/train ; docs.pytorch.org/vision ; lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision. Versions réellement installées dans requirements-lock.txt.'),
    ])
    document('RoadSign_Rapport_Technique.pdf', pages)
    document('RoadSign_Note_de_Cadrage.pdf', [
        [p('Note de cadrage  /  RoadSign', 'Heading'), p('Zouhair Eouichak | Malak Bartal | Aymane El Youssi | TP B | UIR<br/>Sujet C - Client : équipementier ADAS'),
         p('Ce que doit recevoir le client', 'Subheading'), p('Le client doit pouvoir relier chaque panneau de la scène à une position et à une classe. Une erreur de type reste un échec, même si la boîte est bien placée. Le protocole distingue donc la localisation seule de la reconnaissance complète et mesure le délai de réponse par image.'),
         p('Données et audit initial', 'Subheading'), table(['Jeu', 'Rôle', 'Train / validation / test'], [['GTSDB', 'Scènes et boîtes', '500 / 100 / 300'], ['GTSRB', 'Vignettes, 43 classes', '31 379 / 7 830 / 12 630']], [80, 180, 240]),
         p('Analyse d’entraînement : 851 boîtes GTSDB après suppression d’un doublon documenté, 94 scènes vides conservées, 299 objets de petit côté <32 px. GTSRB conserve 39 209 vignettes; déséquilibre entre classes. Les chiffres proviennent de l’audit reproductible, sans utilisation des labels du test pour décider.'),
         image(FIG/'data_analysis.png', maxheight=180),
         p('Périmètre', 'Subheading'), p('Baseline classique sans apprentissage; CNN propre comparé à MobileNet ImageNet; YOLOv8n comparé à Faster R-CNN; IoU et NMS propres; démonstrateur à commande; mesure précision/vitesse/taille, robustesse, rapport et soutenance.')],
        [p('Plan de validation et risques techniques', 'Heading'), p('Évaluation', 'Subheading'),
         p('Graine 2026. GTSRB : séparation par piste et fusion des doublons exacts. GTSDB : blocs de 20 et fusion par similarité des scènes. Manifeste sauvegardé; chevauchement de groupes et de pixels exacts nul. La validation seule choisit modèles et seuils. Après gel des empreintes, une seule évaluation rapportée utilise les tests officiels. La validation GTSDB contient 30 types; le module de localisation utilise une classe panneau.'),
         table(['Risque', 'Réponse et limite'], [['Petits panneaux / peu de scènes', 'Transfert COCO, comparaison des familles, mesures par taille.'], ['Fuite par scènes ou pistes proches', 'Groupes, hashes, inspection; heuristique non exhaustive.'], ['Surapprentissage / classes rares', 'Expériences contrôlées, dropout, F1 macro et métriques par classe.'], ['Vitesse et matériel', 'GPU déclaré, préchauffage, lot 1; pas de revendication embarquée.'], ['Crédits/cloud', 'Calcul local; aucun service Azure créé.']], [175, 325]),
         p('Objectifs proposés avant entraînement', 'Subheading'), p('F1 macro classification >=0,90; AP50 localisation >=0,80 et rappel >=0,80; latence pipeline <=50 ms sur GPU local; poids combinés <=50 Mo. Objectifs non validés formellement par l’enseignante.'),
         p('Plan et responsabilités', 'Subheading'), p('S1 : données et cadrage; S2 : conception/baseline; S3 : classification; S4 : détection et intégration; S5 : test gelé et recette. Répartition proposée pour la soutenance : Zouhair Eouichak (données et classification), Malak Bartal (détection et démonstration), Aymane El Youssi (erreurs, robustesse et conformité). Chaque étudiant doit maîtriser toute la chaîne pour les questions individuelles.'),
         p('Livrables', 'Subheading'), p('Note de cadrage de 2 pages, dossier de conception de 4 pages, rapport technique de 10 pages au maximum, code et poids reproductibles, et soutenance de 15 minutes avec démonstration.')]
    ])
    document('RoadSign_Dossier_de_Conception.pdf', [
        [p('Dossier de conception  /  RoadSign', 'Heading'), p('Zouhair Eouichak | Malak Bartal | Aymane El Youssi | TP B | UIR'),
         p('Deux décisions pour chaque panneau', 'Subheading'), p('Le détecteur répond à la question « où se trouve le panneau ? ». Le CNN reçoit ensuite une vignette de chaque région retenue et choisit parmi 43 classes. Utiliser le même classifieur dans les deux chaînes permet de comparer les détecteurs sur les mêmes scènes.'),
         diagram(),
         p('Une classe de localisation évite de demander un apprentissage de 43 types à seulement 500 scènes et une validation sans tous les types. La reconnaissance exploite GTSRB; le changement de domaine des crops reste mesuré par l’évaluation de la chaîne complète.'),
         table(['Bloc', 'Interface'], [['Entrée', 'RGB, dimensions originales; référence image.'], ['Détecteur', 'Boîtes xyxy originales + score panneau.'], ['Post-traitement', 'NMS indépendante, bornes clippées, au plus 100 objets.'], ['Classifieur', 'RGB 64x64 normalisé -> 43 logits puis softmax.'], ['Sortie', 'Classe, nom, boîte, scores, nombre, durée; image annotée.']], [140, 360]),
         p('Formats et intégrité', 'Subheading'), p('Les archives originales restent brutes; conversion explicite des bornes et export YOLO normalisé. Audit des boîtes/classes/doublons, scènes vides conservées. La taille maximale des images détecteurs est 640. Le contenu métier ne présente pas les scores comme une certification de sécurité.')],
        [p('2. Calcul des dimensions couche par couche', 'Heading'), p('Hsortie = floor((Hentrée + 2P - D(K-1) - 1)/S + 1). Entrée 3x64x64; chaque convolution préserve H/W, le pooling les divise par deux.'),
         table(['Couche', 'Dimensions', 'Paramètres'], layer_values, [265, 105, 130]),
         p(f'Total : {parameters:,}, calcul manuel égal au code. Cross-entropy sur logits, softmax réservé aux scores. BatchNorm, ReLU et dropout justifiés dans le rapport. MobileNetV3 Small constitue le transfert et utilise son dropout natif 0,2.'),
         p('Prétraitement commun : resize bilinéaire 64x64 et normalisation ImageNet. Augmentations CNN : rotation environ ±8°, translation ±8%, échelle 0,9-1,1 et luminosité 0,85-1,15; aucun miroir qui changerait le sens de certains panneaux.')],
        [p('3. Comparaisons à conditions contrôlées', 'Heading'),
         table(['Jeu', 'Train', 'Validation', 'Test'], [['GTSDB', 500, 100, 300], ['GTSRB', 31379, 7830, 12630]], [125, 125, 125, 125]),
         p('GTSRB : groupes par piste/classe, fusion des doublons exacts. GTSDB : blocs temporels et fusion de similarité; graine 2026; aucun chevauchement exact. Les classes absentes en validation GTSDB sont signalées. Aucun label du test ne choisit le modèle ou les seuils.'),
         table(['Expérience', 'Optimiseur / LR', 'Dropout', 'F1 val. mesurée', 'Budget'], comparison, [120, 140, 65, 95, 80]),
         p('Le plan contrôlé varie un seul facteur par rapport au CNN de base. Le transfert est une comparaison d’architecture, pas une ablation à un facteur. Même nombre d’époques, lot 256, même prétraitement et mêmes métriques. Les modèles sont choisis par validation macro F1; les courbes permettent de diagnostiquer sous/surapprentissage.'),
         p('Deux détecteurs : YOLOv8n et Faster R-CNN MobileNetV3 FPN, 40 époques, initialisation COCO. La taille maximale et le découpage sont communs; les lots et augmentations diffèrent et sont enregistrés. Le budget égal en époques ne signifie pas un coût de calcul égal.')],
        [p('4. Choix des seuils et critères de recette', 'Heading'),
         table(['Famille', 'NMS', 'Confiance détecteur', 'Score métier'], threshold_values, [110, 100, 145, 145]),
         p('Ces valeurs ont été obtenues par balayage sur validation : NMS 0,3/0,5/0,7; confiance détecteur 0,1/0,25/0,4/0,6/0,75; score combiné 0,05/0,1/0,25/0,4/0,6. F1 choisit le point métier. AP50 de la chaîne choisit le détecteur recommandé. Les empreintes sont gelées avant le test.'),
         table(['Objectif proposé', 'Seuil', 'Preuve prévue'], [['Classification', 'F1 macro >=0,90', 'CSV 43 classes et confusion.'], ['Localisation', 'AP50 et rappel >=0,80', 'TorchMetrics + appariement fixe.'], ['Vitesse locale', '<=50 ms/image', 'GPU déclaré, lot 1, préchauffage.'], ['Légèreté', '<=50 Mo combinés', 'Nombre de paramètres, taille des fichiers.'], ['Robustesse', 'Résultats par conditions', 'Taille, éclairage, scènes vides, effectifs.']], [160, 135, 205]),
         p('IoU et NMS : cas connus, intersections nulles, seuils/ties, entrées invalides. Métriques : doublons, classes erronées et scènes vides. Reproduction : sources originales, versions exactes, graines, configurations, splits, courbes et poids. Le test final est verrouillé et ses prédictions sont conservées pour reconstruire les livrables sans nouvelle inférence.'),
         p('Limites de conception : pas de mesure sur carte embarquée, une graine, cache RAM YOLO sans garantie bit à bit et regroupement de scènes heuristique. Les objectifs chiffrés restent des propositions d’ingénierie.')]
    ])
    print('Generated: 10-page report, 2-page scoping note and 4-page design dossier.')


if __name__ == '__main__':
    main()
