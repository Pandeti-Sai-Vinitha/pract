import fitz  # PyMuPDF
import easyocr
import pandas as pd
import re
import os
import warnings
import cv2

warnings.filterwarnings("ignore", category=DeprecationWarning)

reader = easyocr.Reader(['en'])


def convert_page_to_image(pdf_path, page_num):
    doc = fitz.open(pdf_path)
    page = doc.load_page(page_num - 1)
    pix = page.get_pixmap(dpi=300)
    img_path = f"page_{page_num}.png"
    pix.save(img_path)
    return img_path


def extract_text_blocks(img_path, page_num):
    try:
        results = reader.readtext(img_path)
        results = [r for r in results if r[2] > 0.7 or is_bold_candidate(r[1])]  # confidence filter
        print(f"\n🔍 OCR results for Page {page_num}:")
        for _, text, conf in results[:10]:
            print(f"{text} (conf: {conf:.2f})")
        draw_debug_boxes(img_path, results, page_num)
        return results
    except Exception as e:
        print(f"[ERROR] EasyOCR → Page {page_num} → {e}")
        return []


def draw_debug_boxes(img_path, results, page_num):
    img = cv2.imread(img_path)
    for bbox, text, conf in results:
        pt1 = tuple(map(int, bbox[0]))
        pt2 = tuple(map(int, bbox[2]))
        cv2.rectangle(img, pt1, pt2, (0, 255, 0), 1)
    cv2.imwrite(f"debug_page_{page_num}.png", img)


def cluster_columns_adaptive(row_items, threshold=60):
    row_items = sorted(row_items)
    clusters = []
    current_cluster = [row_items[0][1]]
    last_x = row_items[0][0]

    for x, text in row_items[1:]:
        if abs(x - last_x) < threshold:
            current_cluster.append(text)
        else:
            clusters.append(current_cluster)
            current_cluster = [text]
        last_x = x
    clusters.append(current_cluster)
    return [", ".join(cluster) for cluster in clusters]


def group_text_into_rows_and_columns(results):
    rows = {}
    for bbox, text, _ in results:
        y_center = (bbox[0][1] + bbox[2][1]) / 2
        x_center = (bbox[0][0] + bbox[2][0]) / 2
        row_key = round(y_center / 5) * 5
        rows.setdefault(row_key, []).append((x_center, text))

    table = []
    for y in sorted(rows.keys()):
        clustered = cluster_columns_adaptive(rows[y])
        if len(clustered) > 1:
            table.append(clustered)
    return pd.DataFrame(table)


def split_compound_rows(df):
    new_rows = []
    for _, row in df.iterrows():
        label = str(row.iloc[0])
        values = row.iloc[1:].tolist()
        segments = re.split(r'(?<=[a-z])(?=[A-Z])|(?<=:)\s+|(?<=\))\s+', label)
        segments = [seg.strip() for seg in segments if seg.strip()]
        if len(segments) == len(values):
            for seg, val in zip(segments, values):
                new_rows.append([seg] + [val])
        else:
            new_rows.append([label] + values)
    return pd.DataFrame(new_rows, columns=["Metric"] + df.columns[1:].tolist())


def extract_tables_easyocr(pdf_path, page_nums):
    all_cleaned = []
    for page_num in page_nums:
        img_path = convert_page_to_image(pdf_path, page_num)
        results = extract_text_blocks(img_path, page_num)
        df = group_text_into_rows_and_columns(results)
        if not df.empty:
            df = df.dropna(how='all').replace('', pd.NA).dropna(how='all', axis=1)
            if df.shape[1] > 1:
                df.rename(columns={df.columns[0]: "Metric"}, inplace=True)
            df = split_compound_rows(df)
            all_cleaned.append(df.reset_index(drop=True))
            print(f"[INFO] OCR table extracted → Page {page_num}")
        else:
            print(f"[WARNING] EasyOCR → Page {page_num} → No table-like structure detected")
    return all_cleaned


def is_bold_candidate(text):
    return any(keyword in text for keyword in ["Particulars", "₹", "Total", "30 June", "Revenue"])


# 🧪 Run the extractor
pdf_path = r"C:\Users\2000166070\Downloads\sample1_dhrp.pdf"
pdf_path = r"C:\Users\2000166070\Downloads\sample1_dhrp.pdf"
pages_to_try = [1, 2, 3, 4, 5]
tables = extract_tables_easyocr(pdf_path, pages_to_try)

# Step 2: Summary
print(f"\n✅ Total tables extracted: {len(tables)} from pages {pages_to_try}")

# Step 3: Export to CSV
os.makedirs("extracted_tables", exist_ok=True)
for i, df in enumerate(tables):
    page = pages_to_try[i] if i < len(pages_to_try) else "unknown"
    filename = f"extracted_tables/table_{i + 1}_page_{page}.csv"
    df.to_csv(filename, index=False)
    print(f"📁 Saved: {filename}")
    print(df.head())