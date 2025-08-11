const fs = require('fs');
const sharp = require('sharp');
const mySdk = require('./ppocr.js');

// 使用 async 函数来方便地处理 Promise
async function main() {
    try {
        // 2. 首先，必须初始化 SDK，等待它准备就绪
        await mySdk.init();

        // 3. 现在可以像调用普通函数一样调用 SDK 功能了
        console.log("Loading model files...");
        const det_pmem_data = fs.readFileSync("../model/PP_OCRv5_mobile_det.ncnn.param");
        const det_bmem_data = fs.readFileSync("../model/PP_OCRv5_mobile_det.ncnn.bin");

        const rec_pmem_data = fs.readFileSync("../model/PP_OCRv5_mobile_rec.ncnn.param");
        const rec_bmem_data = fs.readFileSync("../model/PP_OCRv5_mobile_rec.ncnn.bin");

        console.log("Creating network...");
        const net = mySdk.createOCR(det_pmem_data, det_bmem_data, rec_pmem_data, rec_bmem_data);

        if (net === 0) {
            console.error("Failed to create ncnn net.");
            return;
        }

        console.log(`Successfully created ncnn net. Pointer: ${net}`);

        let arr = ["ocr_1.png", "ocr_2.png"]
        for (let index = 0; index < 2; index++) {
            const { data: imageData, info: imageInfo } = await sharp(arr[index])
                .ensureAlpha()
                .raw()
                .toBuffer({ resolveWithObject: true });

            const { width, height } = imageInfo;
            console.log(`Image dimensions: ${width}x${height}`);
            console.log("Running OCR detection...");
            const startTime = Date.now();
            const jsonResult = mySdk.detectOCR(net, imageData, width, height);
            const endTime = Date.now();
            console.log(`Detection finished in ${endTime - startTime}ms.`);
            if (jsonResult) {
                console.log("OCR Detection successful. Result:");
                const resultObj = JSON.parse(jsonResult);
                console.log(JSON.stringify(resultObj, null, 2));
            } else {
                console.error("OCR detection failed or returned no result.");
            }
        }

        console.log("Destroying network...");
        mySdk.destroyOCR(net);
        console.log("Network destroyed.");

    } catch (error) {
        console.error("An error occurred in main function:", error);
    }
}

// 运行主程序
main();