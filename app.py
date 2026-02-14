import os
import sys
import threading
import time
import itertools

def spinner_task(stop_event):
    spinner = itertools.cycle(['|', '/', '-', '\\'])
    while not stop_event.is_set():
        sys.stdout.write(f"\r [~] Loading AI Components {next(spinner)} ")
        sys.stdout.flush()
        time.sleep(0.1)
    sys.stdout.write("\r [+] AI Components Loaded!          \n")

print("\n [>] Initializing Batch Compressor...")
stop_loader = threading.Event()
loader_thread = threading.Thread(target=spinner_task, args=(stop_loader,))
loader_thread.start()

try:
    print("\n [>] SYSTEM DIAGNOSTICS:", flush=True)
    print(f"     - Interpreter: {sys.executable}", flush=True)
    import torch
    cuda_val = torch.cuda.is_available()
    print(f"     - Torch Version: {torch.__version__}", flush=True)
    print(f"     - CUDA Available: {cuda_val}", flush=True)
    if cuda_val:
        print(f"     - GPU Name: {torch.cuda.get_device_name(0)}", flush=True)
    
    import flet as ft
    from processor import ImageProcessor
finally:
    stop_loader.set()
    loader_thread.join()

print(" [>] Launching UI Interface...", flush=True)


def main(page: ft.Page):
    page.title = "AI Image Captioner & Compressor"
    page.theme_mode = "dark"
    page.bgcolor = "#0f172a"
    page.padding = 40
    page.scroll = "auto"

    # State text
    source_val = ft.Text("No source selected", size=14, color="#94A3B8", italic=True)
    output_val = ft.Text("No output selected", size=14, color="#94A3B8", italic=True)
    is_zip = ft.Checkbox(label="Source is a ZIP file", label_style=ft.TextStyle(size=14, color="#CBD5E1"))
    status = ft.Text("Ready", size=16, color="#CBD5E1")
    pbar = ft.ProgressBar(width=600, value=0, color="#60A5FA", bgcolor="#1e293b")
    log_area = ft.ListView(spacing=5, auto_scroll=True, height=200)

    def log(msg):
        log_area.controls.append(ft.Text(f"> {msg}", size=12, color="#94A3B8", selectable=True))
        page.update()

    # FilePickers (Services in 0.80.x)
    src_picker = ft.FilePicker()
    out_picker = ft.FilePicker()
    page.services.append(src_picker)
    page.services.append(out_picker)

    async def on_pick_source(e):
        if is_zip.value:
            r = await src_picker.pick_files()
            if r and len(r) > 0:
                source_val.value = r[0].path if hasattr(r[0], "path") else str(r[0])
        else:
            r = await src_picker.get_directory_path()
            if r:
                source_val.value = str(r)
        source_val.color = "white"
        page.update()

    async def on_pick_output(e):
        r = await out_picker.get_directory_path()
        if r:
            output_val.value = str(r)
        output_val.color = "white"
        page.update()

    def on_process(e):
        src = source_val.value
        dst = output_val.value
        if "No " in src or "No " in dst:
            log("ERROR: Select both source and output folder first.")
            return
        
        process_btn.disabled = True
        pbar.value = None
        status.value = "Initializing AI Models & Processing..."
        status.color = "#CBD5E1"
        page.update()

        def work():
            try:
                p = ImageProcessor(log_callback=log)
                p.process_all(src, dst)
                status.value = "Success! All images processed."
                status.color = "#4ADE80"
            except Exception as ex:
                log(f"CRITICAL ERROR: {ex}")
                status.value = "Processing Failed"
                status.color = "#F87171"
            finally:
                process_btn.disabled = False
                pbar.value = 1
                page.update()

        threading.Thread(target=work, daemon=True).start()

    # UI Controls (Removing icons which break rendering)
    source_btn = ft.ElevatedButton("Select Source", on_click=on_pick_source)
    output_btn = ft.ElevatedButton("Select Destination", on_click=on_pick_output)
    process_btn = ft.ElevatedButton(
        "PROCESS IMAGES", 
        bgcolor="#2563EB", 
        color="white", 
        on_click=on_process,
        height=50,
        width=300
    )

    # Building UI
    page.add(
        ft.Text("Batch Captioner & Compressor", size=32, weight="bold", color="white"),
        ft.Text("AI-powered AVIF compression with descriptive filenames.", color="#94A3B8"),
        ft.Divider(height=20, color="transparent"),
        
        ft.Text("1: Select Source", size=18, weight="bold", color="#BFDBFE"),
        ft.Row([source_btn, is_zip]),
        source_val,
        ft.Divider(height=15, color="transparent"),
        
        ft.Text("2: Select Destination Folder", size=18, weight="bold", color="#BFDBFE"),
        output_btn,
        output_val,
        ft.Divider(height=30, color="transparent"),
        
        ft.Row([process_btn], alignment="center"),
        ft.Row([status], alignment="center"),
        ft.Row([pbar], alignment="center"),
        
        ft.Divider(height=20, color="transparent"),
        ft.Text("Execution Logs", size=14, weight="bold", color="#CBD5E1"),
        log_area,
    )


if __name__ == "__main__":
    # Modern Flet 0.80.x+ use .run() or just the target
    ft.app(target=main)
