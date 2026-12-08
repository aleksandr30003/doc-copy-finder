import os
import json
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

# Библиотеки для извлечения текста
from docx import Document
from pptx import Presentation
import openpyxl
from pypdf import PdfReader
from striprtf.striprtf import rtf_to_text

# Библиотеки для сравнения текста
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

STATE_FILE = "state.json"
SUPPORTED_EXTS = {".txt", ".rtf", ".pdf", ".docx", ".pptx", ".xlsx"}
SIMILARITY_THRESHOLD = 0.30  # показывать пары с совпадением выше 30%


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"processed_folders": []}


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def extract_text_safe(filepath: Path) -> str:
    """Извлекает текст из разных форматов, возвращает пустую строку при ошибке."""
    ext = filepath.suffix.lower()
    text = ""
    try:
        if ext == ".txt":
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        elif ext == ".rtf":
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                text = rtf_to_text(f.read())
        elif ext == ".pdf":
            reader = PdfReader(str(filepath))
            for page in reader.pages:
                text += (page.extract_text() or "") + "\n"
        elif ext == ".docx":
            doc = Document(str(filepath))
            text = "\n".join([p.text for p in doc.paragraphs])
        elif ext == ".pptx":
            prs = Presentation(str(filepath))
            for slide in prs.slides:
                for shape in slide.shapes:
                    if hasattr(shape, "text"):
                        text += shape.text + "\n"
        elif ext == ".xlsx":
            wb = openpyxl.load_workbook(str(filepath), read_only=True, data_only=True)
            for sheet in wb.worksheets:
                for row in sheet.iter_rows(values_only=True):
                    text += " ".join([str(cell) for cell in row if cell is not None]) + "\n"
        return text
    except Exception:
        return ""


def collect_files(folder: Path):
    """Собирает все поддерживаемые файлы в папке."""
    files = []
    if not folder.is_dir():
        return files
    for entry in folder.iterdir():
        if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTS:
            files.append(entry)
    return files


def analyze_folders(root_folder: Path, reindex_set: set, state: dict) -> str:
    """Анализирует подпапки и сравнивает файлы."""
    lines = []
    processed = set(state.get("processed_folders", []))
    all_files = []

    for folder in sorted(root_folder.iterdir()):
        if not folder.is_dir():
            continue
        folder_name = folder.name
        need_reindex = folder_name in reindex_set

        if folder_name in processed and not need_reindex:
            lines.append(f"[Пропуск] {folder_name} (уже обработана, нет галочки)")
            continue

        files = collect_files(folder)
        if not files:
            lines.append(f"[Пусто] {folder_name} (нет поддерживаемых файлов)")
            continue

        lines.append(f"[Обработка] {folder_name}: {len(files)} файлов")
        all_files.extend(files)

        if folder_name not in processed:
            processed.add(folder_name)

    if not all_files:
        state["processed_folders"] = list(processed)
        save_state(state)
        return "\n".join(lines) + "\n\nНет файлов для анализа."

    # Извлекаем текст
    texts = []
    names = []
    for f in all_files:
        txt = extract_text_safe(f)
        if txt.strip():
            texts.append(txt)
            names.append(f.parent.name + "/" + f.name)

    if len(texts) < 2:
        state["processed_folders"] = list(processed)
        save_state(state)
        return "\n".join(lines) + f"\n\nНедостаточно файлов с текстом ({len(texts)})."

    # TF-IDF + косинусное сходство
    vectorizer = TfidfVectorizer(max_features=5000, stop_words=None)
    try:
        tfidf_matrix = vectorizer.fit_transform(texts)
    except ValueError:
        state["processed_folders"] = list(processed)
        save_state(state)
        return "\n".join(lines) + "\n\nНе удалось построить TF-IDF."

    sim_matrix = cosine_similarity(tfidf_matrix)
    results = []
    n = len(names)
    
    for i in range(n):
        for j in range(i + 1, n):
            score = sim_matrix[i][j]
            if score >= SIMILARITY_THRESHOLD:
                results.append((names[i], names[j], score))

    results.sort(key=lambda x: x[2], reverse=True)

    lines.append("\n" + "=" * 60)
    if results:
        lines.append(f"Найдено пар с совпадением ≥ {int(SIMILARITY_THRESHOLD*100)}%: {len(results)}")
        lines.append("-" * 60)
        for a, b, s in results:
            lines.append(f"{s*100:.1f}%  |  {a}  <-->  {b}")
    else:
        lines.append(f"Пар с совпадением ≥ {int(SIMILARITY_THRESHOLD*100)}% не найдено.")

    state["processed_folders"] = list(processed)
    save_state(state)
    return "\n".join(lines)


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Поиск копий текстовых документов")
        self.root.geometry("900x700")
        self.state = load_state()
        self.root_folder = None
        self.folder_items = {}
        self.folder_reindex = {}

        # Верхняя панель
        top = ttk.Frame(root, padding=8)
        top.pack(fill="x")
        ttk.Button(top, text="Выбрать корневую папку", command=self.choose_folder).pack(side="left")
        self.path_label = ttk.Label(top, text="Папка не выбрана", foreground="gray")
        self.path_label.pack(side="left", padx=10)

        # Список подпапок
        tree_frame = ttk.Frame(root, padding=8)
        tree_frame.pack(fill="both", expand=False)
        ttk.Label(tree_frame, text="Подпапки (клик по галочке — переиндексировать):").pack(anchor="w")
        self.tree = ttk.Treeview(tree_frame, columns=("reindex",), show="tree headings", height=8)
        self.tree.heading("#0", text="Папка")
        self.tree.heading("reindex", text="Переиндексация")
        self.tree.column("#0", width=500)
        self.tree.column("reindex", width=120, anchor="center")
        self.tree.pack(fill="x", pady=4)
        self.tree.bind("<Button-1>", self.on_tree_click)

        # Кнопка запуска
        btn_frame = ttk.Frame(root, padding=8)
        btn_frame.pack(fill="x")
        ttk.Button(btn_frame, text="Запустить анализ", command=self.run_analysis).pack(side="left")

        # Результаты
        result_frame = ttk.Frame(root, padding=8)
        result_frame.pack(fill="both", expand=True)
        ttk.Label(result_frame, text="Результаты:").pack(anchor="w")
        self.result_text = tk.Text(result_frame, wrap="word", height=15)
        scrollbar = ttk.Scrollbar(result_frame, orient="vertical", command=self.result_text.yview)
        self.result_text.configure(yscrollcommand=scrollbar.set)
        self.result_text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def choose_folder(self):
        path = filedialog.askdirectory(title="Выберите корневую папку с подпапками")
        if not path:
            return
        self.root_folder = Path(path)
        self.path_label.config(text=str(self.root_folder))
        self.refresh_tree()

    def refresh_tree(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.folder_items.clear()
        self.folder_reindex.clear()

        if not self.root_folder or not self.root_folder.is_dir():
            return

        for folder in sorted(self.root_folder.iterdir()):
            if folder.is_dir():
                name = folder.name
                already = name in self.state.get("processed_folders", [])
                checked = False 
                symbol = "☑" if checked else "☐"
                item_id = self.tree.insert("", "end", text=name, values=(symbol,))
                self.folder_items[name] = item_id
                self.folder_reindex[name] = checked
                if already:
                    self.tree.item(item_id, tags=("processed",))
        self.tree.tag_configure("processed", foreground="gray")

    def on_tree_click(self, event):
        region = self.tree.identify("region", event.x, event.y)
        if region != "cell":
            return
        column = self.tree.identify_column(event.x)
        if column != "#1":
            return
        item = self.tree.identify_row(event.y)
        if not item:
            return
        folder_name = None
        for name, iid in self.folder_items.items():
            if iid == item:
                folder_name = name
                break
        if folder_name is None:
            return
        self.folder_reindex[folder_name] = not self.folder_reindex[folder_name]
        symbol = "☑" if self.folder_reindex[folder_name] else "☐"
        self.tree.set(item, "reindex", symbol)

    def run_analysis(self):
        if not self.root_folder or not self.root_folder.is_dir():
            messagebox.showwarning("Папка не выбрана", "Сначала выберите корневую папку.")
            return

        reindex_set = {name for name, checked in self.folder_reindex.items() if checked}
        self.result_text.delete("1.0", "end")
        self.result_text.insert("1.0", "Анализ запущен...\n")
        self.root.update()

        try:
            result = analyze_folders(self.root_folder, reindex_set, self.state)
            self.result_text.delete("1.0", "end")
            self.result_text.insert("1.0", result)
        except Exception as e:
            self.result_text.delete("1.0", "end")
            self.result_text.insert("1.0", f"Ошибка: {e}")
        
        self.refresh_tree()


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()