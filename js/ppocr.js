const createWasmModule = require('./ppocr_sdk.js');

const sdk = {
    wasmModule: null,
    api: {
        ppocr_create: null,
        ppocr_destroy: null,
        ppocr_detect: null,
        ppocr_detect_free: null,
    },
    isInitialized: false,
};

async function init() {
    if (sdk.isInitialized) {
        console.log("SDK already initialized.");
        return;
    }

    sdk.wasmModule = await createWasmModule();

    sdk.api.ppocr_create = sdk.wasmModule.cwrap(
        'ppocr_create', 'number', ['number', 'number', 'number', 'number']
    );

    sdk.api.ppocr_destroy = sdk.wasmModule.cwrap(
        'ppocr_destroy', null, ['number']
    );


    sdk.api.ppocr_detect = sdk.wasmModule.cwrap(
        'ppocr_detect', 'number', ['number', 'number', 'number', 'number']
    );


    sdk.api.ppocr_detect_free = sdk.wasmModule.cwrap(
        'ppocr_detect_free', null, ['number']
    );

    sdk.isInitialized = true;
    console.log("SDK Wrapper initialized successfully.");
}

/**
 * 从模型文件的 buffer 创建一个 OCR 实例句柄。
 * @param {Buffer} detParamBuffer - det .param 文件的 Buffer 数据。
 * @param {Buffer} detBinBuffer - det .bin 文件的 Buffer 数据。
 * @param {Buffer} recParamBuffer - rec .param 文件的 Buffer 数据。
 * @param {Buffer} recBinBuffer - rec .bin 文件的 Buffer 数据。
 * @returns {object|null} 返回一个包含实例和内存指针的句柄对象，如果失败则返回 null。
 */
function createOCR(detParamBuffer, detBinBuffer, recParamBuffer, recBinBuffer) {
    if (!sdk.isInitialized) {
        throw new Error("SDK not initialized. Please call init() first.");
    }

    // 这些指针需要与 ocr 实例共存亡，所以我们把它们都保存下来。
    let det_pmem_ptr = 0;
    let det_bmem_ptr = 0;
    let rec_pmem_ptr = 0;
    let rec_bmem_ptr = 0;
    let ocr_ptr = 0;

    try {
        det_pmem_ptr = sdk.wasmModule._malloc(detParamBuffer.length);
        det_bmem_ptr = sdk.wasmModule._malloc(detBinBuffer.length);
        rec_pmem_ptr = sdk.wasmModule._malloc(recParamBuffer.length);
        rec_bmem_ptr = sdk.wasmModule._malloc(recBinBuffer.length);

        if (!det_pmem_ptr || !det_bmem_ptr || !rec_pmem_ptr || !rec_bmem_ptr) {
            throw new Error("Failed to allocate memory for model buffers in WASM heap.");
        }

        sdk.wasmModule.HEAPU8.set(detParamBuffer, det_pmem_ptr);
        sdk.wasmModule.HEAPU8.set(detBinBuffer, det_bmem_ptr);
        sdk.wasmModule.HEAPU8.set(recParamBuffer, rec_pmem_ptr);
        sdk.wasmModule.HEAPU8.set(recBinBuffer, rec_bmem_ptr);

        ocr_ptr = sdk.api.ppocr_create(det_pmem_ptr, det_bmem_ptr, rec_pmem_ptr, rec_bmem_ptr);

        if (!ocr_ptr) {
            throw new Error("ppocr_create failed and returned a null pointer.");
        }

        const ocrHandle = {
            ocrPtr: ocr_ptr,
            modelBufferPtrs: {
                detParam: det_pmem_ptr,
                detBin: det_bmem_ptr,
                recParam: rec_pmem_ptr,
                recBin: rec_bmem_ptr,
            }
        };

        return ocrHandle;

    } catch (e) {
        console.error("Error during OCR instance creation:", e);
        if (det_pmem_ptr) sdk.wasmModule._free(det_pmem_ptr);
        if (det_bmem_ptr) sdk.wasmModule._free(det_bmem_ptr);
        if (rec_pmem_ptr) sdk.wasmModule._free(rec_pmem_ptr);
        if (rec_bmem_ptr) sdk.wasmModule._free(rec_bmem_ptr);
        if (ocr_ptr) sdk.api.ppocr_destroy(ocr_ptr);
        return null;
    }
}

/**
 * 使用已创建的 OCR 实例检测图片中的文字。
 * @param {object} ocrHandle - createOCR 返回的句柄对象。
 * @param {Buffer|Uint8Array} image - 包含图片原始像素数据的 Buffer (例如 RGBA 格式)。
 * @param {number} w - 图片宽度。
 * @param {number} h - 图片高度。
 * @returns {string|null} 返回包含识别结果的 JSON 字符串，如果出错则返回 null。
 */
function detectOCR(ocrHandle, image, w, h) {
    if (!sdk.isInitialized) {
        throw new Error("SDK not initialized. Please call init() first.");
    }

    if (!ocrHandle || !ocrHandle.ocrPtr) {
        console.error("Invalid OCR handle provided to detectOCR.");
        return null;
    }

    let image_mem_ptr = 0;
    let result_ptr = 0;
    let result_json = null;

    try {
        image_mem_ptr = sdk.wasmModule._malloc(image.length);
        if (image_mem_ptr === 0) {
            throw new Error("Failed to allocate memory for image in WASM heap.");
        }
        sdk.wasmModule.HEAPU8.set(image, image_mem_ptr);
        result_ptr = sdk.api.ppocr_detect(ocrHandle.ocrPtr, image_mem_ptr, w, h);
        if (result_ptr) {
            result_json = sdk.wasmModule.UTF8ToString(result_ptr);
        } else {
            console.error("OCR detection failed, ppocr_detect returned a null pointer.");
        }
    } catch (e) {
        console.error("An error occurred during OCR detection:", e);
        result_json = null;
    } finally {
        if (image_mem_ptr) {
            sdk.wasmModule._free(image_mem_ptr);
        }
        if (result_ptr) {
            sdk.api.ppocr_detect_free(result_ptr);
        }
    }
    return result_json;
}

/**
 * 销毁一个 OCR 实例句柄并释放所有相关内存。
 * @param {object} ocrHandle - createOCR 返回的句柄对象。
 */
function destroyOCR(ocrHandle) {
    if (!sdk.isInitialized) {
        throw new Error("SDK not initialized. Please call init() first.");
    }
    if (!ocrHandle) {
        console.log("destroyOCR called with null or undefined handle. Nothing to do.");
        return;
    }

    if (ocrHandle.ocrPtr) {
        sdk.api.ppocr_destroy(ocrHandle.ocrPtr);
    }
    const ptrs = ocrHandle.modelBufferPtrs;
    if (ptrs) {
        if (ptrs.detParam) sdk.wasmModule._free(ptrs.detParam);
        if (ptrs.detBin) sdk.wasmModule._free(ptrs.detBin);
        if (ptrs.recParam) sdk.wasmModule._free(ptrs.recParam);
        if (ptrs.recBin) sdk.wasmModule._free(ptrs.recBin);
        console.log("WASM memory for model buffers freed.");
    }
}

module.exports = {
    init,
    createOCR,
    detectOCR,
    destroyOCR,
};