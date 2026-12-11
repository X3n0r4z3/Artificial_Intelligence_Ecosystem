from PIL import Image, ImageFilter, ImageEnhance, ImageOps, ImageChops
import matplotlib.pyplot as plt
import os


def apply_blur_filter(image_path, output_path="blurred_image.png"):
    try:
        img = Image.open(image_path)
        img_resized = img.resize((128, 128))
        img_blurred = img_resized.filter(ImageFilter.GaussianBlur(radius=2))

        plt.imshow(img_blurred)
        plt.axis('off')
        plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
        plt.close()
        print(f"Processed image saved as '{output_path}'.")

    except Exception as e:
        print(f"Error processing image: {e}")


def apply_cyberpunk_neon_filter(
    image_path,
    output_path="cyberpunk_image.png",
    edge_strength=1.8,
    glow_radius=4,
    saturation=1.45,
    contrast=1.25
):
    """
    Applies a Cyberpunk Neon Edge-Glow filter by shifting shadows toward deep
    indigo/cyan, highlights toward magenta, and blending blurred neon edges.
    """
    try:
        img = Image.open(image_path).convert("RGB")
        img_resized = img.resize((512, 512))

        # 1. Boost contrast and saturation for a vivid base
        toned = ImageEnhance.Contrast(img_resized).enhance(contrast)
        toned = ImageEnhance.Color(toned).enhance(saturation)

        # 2. Split channels and apply cool cyan/magenta color grading
        r, g, b = toned.split()
        r_graded = r.point(lambda p: min(255, int(p * 1.12)))
        g_graded = g.point(lambda p: int(p * 0.85))
        b_graded = b.point(lambda p: min(255, int(p * 1.25 + 15)))
        cyber_base = Image.merge("RGB", (r_graded, g_graded, b_graded))

        # 3. Extract edges, colorize them neon cyan/magenta, and soften into a glow
        edges = ImageOps.grayscale(img_resized).filter(ImageFilter.FIND_EDGES)
        edges = ImageEnhance.Contrast(edges).enhance(edge_strength)
        neon_edges = ImageOps.colorize(edges, black="#000000", white="#00F5FF")
        neon_glow = neon_edges.filter(ImageFilter.GaussianBlur(radius=glow_radius))

        # 4. Screen-blend the neon glow onto the graded base image
        combined = ImageChops.screen(cyber_base, neon_glow)
        combined.save(output_path)
        print(f"Cyberpunk neon image saved as '{output_path}'.")

    except Exception as e:
        print(f"Error processing image: {e}")


if __name__ == "__main__":
    print("Artistic Image Filter Processor (type 'exit' to quit)")
    print("Available filters: blur, cyberpunk\n")
    while True:
        image_path = input("Enter image filename (or 'exit' to quit): ").strip()
        if image_path.lower() == 'exit':
            print("Goodbye!")
            break
        if not os.path.isfile(image_path):
            print(f"File not found: {image_path}")
            continue

        choice = input("Choose filter ('blur' or 'cyberpunk'): ").strip().lower()
        base, ext = os.path.splitext(image_path)

        if choice == 'blur':
            output_file = f"{base}_blurred{ext}"
            apply_blur_filter(image_path, output_file)
        elif choice == 'cyberpunk':
            output_file = f"{base}_cyberpunk{ext}"
            apply_cyberpunk_neon_filter(image_path, output_file)
        else:
            print("Unknown filter choice. Please select 'blur' or 'cyberpunk'.")
