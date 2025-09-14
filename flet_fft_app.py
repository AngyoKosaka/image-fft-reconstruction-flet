
from __future__ import annotations
import base64
import io
import flet as ft
import numpy as np
from PIL import Image
from typing import List, Dict, Optional
from scipy.fftpack import fft2, ifft2, fftshift, ifftshift
from skimage.util import img_as_ubyte
from skimage.color import rgb2gray
from skimage.transform import resize
from skimage.data import (
    astronaut, brick, camera, grass, gravel, immunohistochemistry, moon
)

# --- Constants ---
MODE_COUNT = "Count"
MODE_PERCENT = "Percent"

class FFTProcessor:
    """
    Handles all FFT-related image processing tasks, such as loading images,
    performing FFT, sorting frequency components, and reconstructing image
    via inverse FFT.
    """
    def __init__(self, image_size: tuple[int, int] = (256, 256)):
        self.image_size = image_size
        image_dict: Dict[str, np.ndarray] = {
            "Astronaut": astronaut(),
            "Brick": brick(),
            "Camera": camera(),
            "Gravel": gravel(),
            "Grass": grass(),
            "Immunohistochemistry": immunohistochemistry(),
            "Moon": moon()
        }
        self.imgs: Dict[str, np.ndarray] = self._load_and_prepare_images(image_dict)

    def _load_and_prepare_images(self, image_dict: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Loads images, converts them to grayscale, and resize them.
        A size that is a power of 2, like 256x256, is optimal for FFT processing.
        """
        prepared_images = {}
        for name, img in image_dict.items():
            if img.ndim == 3:
                img = rgb2gray(img)
            img_resized = resize(img, self.image_size, anti_aliasing=True)
            prepared_images[name] = img_as_ubyte(img_resized)
        return prepared_images

    def generate_shifted_fft(self, img: np.ndarray) -> np.ndarray:
        """
        Performs a 2D FFT and shifts the zero-frequecy component to the center.
        """
        fft_result = fft2(img)
        return fftshift(fft_result)

    def get_sorted_freq_components(self, fft_shifted: np.ndarray) -> List[Dict]:
        """
        Sorts all frequency components of the FFT by their distance from the center.
        """
        h, w = fft_shifted.shape
        center_x, center_y = h // 2, w // 2
        freq_components = []
        for y in range(h):
            for x in range(w):
                distance = np.sqrt((y - center_y)**2 + (x - center_x)**2)
                freq_components.append({
                    "distance": distance,
                    "value": fft_shifted[y, x],
                    "y": y,
                    "x": x
                })
        freq_components.sort(key = lambda item: item["distance"])
        return freq_components

    def add_frequency_components(self, fft_space_array: np.ndarray, components_to_add: List[Dict]) -> None:
        """
        Adds a list of frequency components to the FFT space array.
        """
        for component in components_to_add:
            y, x = component["y"], component["x"]
            fft_space_array[y, x] = component["value"]

    def perform_inverse_fft(self, fft_space_array: np.ndarray) -> np.ndarray:
        """
        Performs an inverse FFT to transform a frequency space array back to a spatial image.
        """
        ifft_shifted = ifftshift(fft_space_array)
        return ifft2(ifft_shifted).real

def main(page: ft.Page):
    """Main function to build and run the Flet application."""
    fft_processor = FFTProcessor()
    images: Dict[str, np.ndarray] = fft_processor.imgs
    
    # --- Application State ---
    current_mode: str = MODE_COUNT
    is_processing: bool = False
    _fft_shifted: Optional[np.ndarray] = None
    _freq_components: Optional[List[Dict]] = None

    def _show_alert(title: str, message: str):
        """Displays an alert dialog."""
        dlg = ft.AlertDialog(
            modal=True,
            title=ft.Text(title),
            content=ft.Text(message),
            actions=[ft.TextButton("OK", on_click=lambda _: close_dlg())],
            actions_alignment=ft.MainAxisAlignment.END,
        )
        page.dialog = dlg
        dlg.open = True
        page.update()

    def close_dlg():
        page.dialog.open = False
        page.update()

    def numpy_to_base64(img_array: np.ndarray) -> str:
        """Converts a NumPy array to a base64 encoded string for Flet Image."""
        if img_array.dtype != np.uint8:
            min_val, max_val = np.min(img_array), np.max(img_array)
            if min_val == max_val:
                img_norm = np.zeros_like(img_array)
            else:
                img_norm = (img_array - min_val) / (max_val - min_val)
            img_array = (255 * img_norm).astype(np.uint8)
        
        img = Image.fromarray(img_array)
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def load_image(e):
        """Loads the selected image and prepares it for FFT."""
        nonlocal _fft_shifted, _freq_components
        image_name = image_dropdown.value
        if not image_name:
            _show_alert("Alert!", "No image selected")
            return

        img = images[image_name]
        _fft_shifted = fft_processor.generate_shifted_fft(img)
        _freq_components = fft_processor.get_sorted_freq_components(_fft_shifted)
        
        total_components_label.value = f"{len(_freq_components)} pcs"
        original_image.src_base64 = numpy_to_base64(img)
        
        _update_spin_box_settings()
        page.update()

    def run_reconstruction(e):
        """Starts the image reconstruction process."""
        nonlocal is_processing
        if _fft_shifted is None or _freq_components is None:
            _show_alert("Alert!", "Please load an image first!")
            return

        is_processing = True
        fft_space_img = np.zeros_like(_fft_shifted, dtype=complex)
        total_components = len(_freq_components)
        
        try:
            start, stop, step = _get_reconstruction_params(total_components)
        except ValueError:
            _show_alert("Error", "Invalid input for reconstruction parameters.")
            return

        if start >= stop:
            _show_alert("Error", "Start value must be less than stop value.")
            return

        component_indices = list(map(int, np.arange(start, stop + 1, step)))
        if not component_indices or component_indices[-1] < stop:
            component_indices.append(stop)

        last_added_index = 0
        for i, current_index in enumerate(component_indices):
            if not is_processing:
                break
            
            components_to_add = _freq_components[last_added_index:current_index]
            fft_processor.add_frequency_components(fft_space_img, components_to_add)
            
            display_img = fft_processor.perform_inverse_fft(fft_space_img)
            reconstructed_image.src_base64 = numpy_to_base64(display_img)
            
            progress = int(100 * (i + 1) / len(component_indices))
            progress_label.value = f"{progress} %"
            page.update()
            
            last_added_index = current_index
        
        message = "Reconstruction completed" if is_processing else "Processing was stopped."
        _show_alert("Information", message)
        progress_label.value = ""
        is_processing = False
        page.update()

    def _get_reconstruction_params(total_components: int) -> tuple[int, int, int]:
        """Calculates start, stop, and step values from text fields."""
        nonlocal current_mode
        start_val = int(start_textfield.value)
        stop_val = int(stop_textfield.value)
        step_val = int(step_textfield.value)

        if current_mode == MODE_COUNT:
            start = start_val
            stop = stop_val
            step = step_val
        else: # MODE_PERCENT
            start = int(total_components * start_val / 100)
            stop = int(total_components * stop_val / 100)
            step = int(total_components * step_val / 100)
        
        return start, stop, max(1, step)

    def reset_images(e):
        """Clears the images and resets the UI controls."""
        nonlocal _fft_shifted, _freq_components, is_processing
        original_image.src_base64 = None
        reconstructed_image.src_base64 = None
        total_components_label.value = ""
        progress_label.value = ""
        start_textfield.value = "0"
        stop_textfield.value = "0"
        step_textfield.value = "1"
        _fft_shifted = None
        _freq_components = None
        is_processing = False
        page.update()

    def _update_reconstruction_mode(e):
        """Updates the application mode."""
        nonlocal current_mode
        current_mode = e.control.value
        if _freq_components:
            _update_spin_box_settings()

    def _update_spin_box_settings():
        """Configures text field ranges and values based on the current mode."""
        if not _freq_components:
            return
            
        total_components = len(_freq_components)
        if current_mode == MODE_COUNT:
            start_textfield.label = "Start (pcs)"
            stop_textfield.label = "Stop (pcs)"
            step_textfield.label = "Step (pcs)"
            start_textfield.value = "0"
            stop_textfield.value = str(total_components)
            step_textfield.value = str(max(1, total_components // 100))
        else: # MODE_PERCENT
            start_textfield.label = "Start (%)"
            stop_textfield.label = "Stop (%)"
            step_textfield.label = "Step (%)"
            start_textfield.value = "0"
            stop_textfield.value = "100"
            step_textfield.value = "1"
        page.update()

    def _stop_processing(e):
        """Sets the flag to stop the reconstruction loop."""
        nonlocal is_processing
        is_processing = False

    # --- UI Components ---
    page.title = "FFT Image Reconstructor"
    page.window_width = 940
    page.window_height = 720
    page.horizontal_alignment = ft.CrossAxisAlignment.CENTER

    # Control Panel
    mode_radio_group = ft.RadioGroup(
        content=ft.Row([
            ft.Radio(value=MODE_COUNT, label=MODE_COUNT),
            ft.Radio(value=MODE_PERCENT, label=MODE_PERCENT),
        ]),
        value=MODE_COUNT,
        on_change=_update_reconstruction_mode
    )

    start_textfield = ft.TextField(label="Start (pcs)", value="0", width=180)
    stop_textfield = ft.TextField(label="Stop (pcs)", value="0", width=180)
    step_textfield = ft.TextField(label="Step (pcs)", value="1", width=180)

    image_dropdown = ft.Dropdown(
        width=320,
        options=[ft.dropdown.Option(name) for name in images.keys()],
        label="Select Image"
    )
    total_components_label = ft.Text("")
    progress_label = ft.Text("")

    load_button = ft.ElevatedButton("Load Image", on_click=load_image, width=240)
    reconstruct_button = ft.ElevatedButton("FFT Reconstruction", on_click=run_reconstruction, width=240)
    stop_button = ft.ElevatedButton("Stop Processing", on_click=_stop_processing, width=240)
    reset_button = ft.ElevatedButton("Reset Images", on_click=reset_images, width=240)

    control_panel = ft.Column([
        ft.Row([mode_radio_group], alignment=ft.MainAxisAlignment.CENTER),
        ft.Row([start_textfield, stop_textfield, step_textfield], alignment=ft.MainAxisAlignment.CENTER),
        ft.Row([image_dropdown, total_components_label, progress_label], alignment=ft.MainAxisAlignment.CENTER, vertical_alignment=ft.CrossAxisAlignment.CENTER),
        ft.Row([load_button, reconstruct_button], alignment=ft.MainAxisAlignment.CENTER),
        ft.Row([stop_button, reset_button], alignment=ft.MainAxisAlignment.CENTER),
    ])

    # Viewer Panel
    original_image = ft.Image(width=420, height=420)
    reconstructed_image = ft.Image(width=420, height=420)
    
    viewer_panel = ft.Row(
        [
            ft.Column([ft.Text("Original Image", text_align=ft.TextAlign.CENTER), ft.Container(original_image, border=ft.border.all(1))]),
            ft.Column([ft.Text("Reconstructed Image", text_align=ft.TextAlign.CENTER), ft.Container(reconstructed_image, border=ft.border.all(1))]),
        ],
        alignment=ft.MainAxisAlignment.CENTER,
        spacing=20
    )

    page.add(
        ft.Container(control_panel, padding=10),
        ft.Container(viewer_panel, padding=10)
    )
    page.update()

if __name__ == "__main__":
    ft.app(target=main)
