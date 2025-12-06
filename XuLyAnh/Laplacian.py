import cv2
import numpy as np
import os


INPUT_FOLDER = r'C:\Users\ADMIN\Desktop\XuLyAnh\TestingImg'
OUTPUT_FOLDER = r'C:\Users\ADMIN\Desktop\XuLyAnh\KetQua_BaoCao'


def laplacian_gauss():
    # Create ouput folder
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)


    try:
        files = os.listdir(INPUT_FOLDER)
    except FileNotFoundError:
        print(f"LỖI: Không tìm thấy thư mục: {INPUT_FOLDER}")
        return

    valid_extensions = ('.jpg', '.jpeg', '.png', '.tif', '.bmp')
    image_files = [f for f in files if f.lower().endswith(valid_extensions)]

    for filename in image_files:
        input_path = os.path.join(INPUT_FOLDER, filename)
        output_path = os.path.join(OUTPUT_FOLDER, f"Result_{filename}")

        #read the img
        img = cv2.imread(input_path, 0)
        if img is None: continue

        # Img processing (Enhance -> Blur -> Laplacian -> Threshold -> Morphology)
        #8x8 net size cut limit 2
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img_enhanced = clahe.apply(img)

        img_blur = cv2.GaussianBlur(img_enhanced, (7, 7), 0)


        laplacian = cv2.Laplacian(img_blur, cv2.CV_64F, ksize=3)
        laplacian_abs = cv2.convertScaleAbs(laplacian)
        #convert gray to blck and w with the cap being 15
        _, img_binary = cv2.threshold(laplacian_abs, 15, 255, cv2.THRESH_BINARY)
        #morp
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        img_closed = cv2.morphologyEx(img_binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        #closing gap twice

        # Finding bug ..
        contours, _ = cv2.findContours(img_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        img_result = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        defect_count = 0
        total_area = 0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 10: continue  # Bỏ qua nhiễu nhỏ

            defect_count += 1
            total_area += area

            #drawing bug
            cv2.drawContours(img_result, [cnt], -1, (0, 0, 255), 1)
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(img_result, (x, y), (x + w, y + h), (0, 255, 0), 1)

            if area > 20:
                cv2.putText(img_result, f"{int(area)}", (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

        # writing bug count and total bug arena
        summary = f"Loi: {defect_count} | Dien tich: {int(total_area)} px"
        cv2.putText(img_result, summary, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Saving result
        img_color_original = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        #combine img
        combined = np.hstack((img_color_original, img_result))
        cv2.imwrite(output_path, combined)



    print(f"Process completed")


if __name__ == "__main__":
    laplacian_gauss()