#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#define API_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define API_EXPORT __attribute__((visibility("default")))
#endif

#include <string>
#include <sstream>
#include <opencv2/opencv.hpp>
#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include "ncnn/layer.h"
#include "ncnn/net.h"
#include "ppocr_dict.h"
#include "json.hpp"
using json = nlohmann::json;

struct Character
{
    int id;
    float prob;
};

struct Object
{
    cv::RotatedRect rect;
    int orientation;
    float prob;
    std::vector<Character> text;
};

static double contour_score(const cv::Mat &binary, const std::vector<cv::Point> &contour)
{
    cv::Rect rect = cv::boundingRect(contour);
    if (rect.x < 0)
        rect.x = 0;
    if (rect.y < 0)
        rect.y = 0;
    if (rect.x + rect.width > binary.cols)
        rect.width = binary.cols - rect.x;
    if (rect.y + rect.height > binary.rows)
        rect.height = binary.rows - rect.y;

    cv::Mat binROI = binary(rect);

    cv::Mat mask = cv::Mat::zeros(rect.height, rect.width, CV_8U);
    std::vector<cv::Point> roiContour;
    for (size_t i = 0; i < contour.size(); i++)
    {
        cv::Point pt = cv::Point(contour[i].x - rect.x, contour[i].y - rect.y);
        roiContour.push_back(pt);
    }

    std::vector<std::vector<cv::Point>> roiContours = {roiContour};
    cv::fillPoly(mask, roiContours, cv::Scalar(255));

    double score = cv::mean(binROI, mask).val[0];
    return score / 255.f;
}

static cv::Mat get_rotate_crop_image(const cv::Mat &bgr, const Object &object)
{
    const int orientation = object.orientation;
    const float rw = object.rect.size.width;
    const float rh = object.rect.size.height;

    const int target_height = 48;
    const float target_width = rh * target_height / rw;

    cv::Mat dst;

    cv::Point2f corners[4];
    object.rect.points(corners);

    if (orientation == 0)
    {
        std::vector<cv::Point2f> src_pts(3);
        src_pts[0] = corners[0];
        src_pts[1] = corners[1];
        src_pts[2] = corners[3];

        std::vector<cv::Point2f> dst_pts(3);
        dst_pts[0] = cv::Point2f(0, 0);
        dst_pts[1] = cv::Point2f(target_width, 0);
        dst_pts[2] = cv::Point2f(0, target_height);

        cv::Mat tm = cv::getAffineTransform(src_pts, dst_pts);

        cv::warpAffine(bgr, dst, tm, cv::Size(target_width, target_height), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    }
    else
    {
        std::vector<cv::Point2f> src_pts(3);
        src_pts[0] = corners[2];
        src_pts[1] = corners[3];
        src_pts[2] = corners[1];

        std::vector<cv::Point2f> dst_pts(3);
        dst_pts[0] = cv::Point2f(0, 0);
        dst_pts[1] = cv::Point2f(target_width, 0);
        dst_pts[2] = cv::Point2f(0, target_height);

        cv::Mat tm = cv::getAffineTransform(src_pts, dst_pts);

        cv::warpAffine(bgr, dst, tm, cv::Size(target_width, target_height), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    }

    return dst;
}

class PPOCR
{
public:
    int init(const char *det_pmem, const unsigned char *det_bmem, const char *rec_pmem, const unsigned char *rec_bmem);
    void detect(const cv::Mat &bgr, std::vector<Object> &objects);
    void recognize(const cv::Mat &bgr, Object &object);

protected:
    ncnn::Net ppocr_det;
    ncnn::Net ppocr_rec;
};

int PPOCR::init(const char *det_pmem, const unsigned char *det_bmem, const char *rec_pmem, const unsigned char *rec_bmem)
{
    ppocr_det.opt.use_vulkan_compute = false;
    ppocr_rec.opt.use_vulkan_compute = false;

    if (ppocr_det.load_param_mem(det_pmem) != 0)
        return -1;
    if (ppocr_det.load_model(det_bmem) == 0)
        return -2;
    if (ppocr_rec.load_param_mem(rec_pmem) != 0)
        return -3;
    if (ppocr_rec.load_model(rec_bmem) == 0)
        return -4;

    return 0;
}

void PPOCR::detect(const cv::Mat &bgr, std::vector<Object> &objects)
{
    const int target_size = 960;
    int img_w = bgr.cols;
    int img_h = bgr.rows;
    const int target_stride = 32;
    int w = img_w;
    int h = img_h;
    float scale = 1.f;
    if (std::max(w, h) > target_size)
    {
        if (w > h)
        {
            scale = (float)target_size / w;
            w = target_size;
            h = h * scale;
        }
        else
        {
            scale = (float)target_size / h;
            h = target_size;
            w = w * scale;
        }
    }
    ncnn::Mat in = ncnn::Mat::from_pixels_resize(bgr.data, ncnn::Mat::PIXEL_BGR, img_w, img_h, w, h);
    int wpad = (w + target_stride - 1) / target_stride * target_stride - w;
    int hpad = (h + target_stride - 1) / target_stride * target_stride - h;
    ncnn::Mat in_pad;
    ncnn::copy_make_border(in, in_pad, hpad / 2, hpad - hpad / 2, wpad / 2, wpad - wpad / 2, ncnn::BORDER_CONSTANT, 114.f);
    const float mean_vals[3] = {0.485f * 255.f, 0.456f * 255.f, 0.406f * 255.f};
    const float norm_vals[3] = {1 / 0.229f / 255.f, 1 / 0.224f / 255.f, 1 / 0.225f / 255.f};
    in_pad.substract_mean_normalize(mean_vals, norm_vals);

    ncnn::Extractor ex = ppocr_det.create_extractor();
    ex.input("in0", in_pad);
    ncnn::Mat out;
    ex.extract("out0", out);
    const float denorm_vals[1] = {255.f};
    out.substract_mean_normalize(0, denorm_vals);
    cv::Mat pred(out.h, out.w, CV_8UC1);
    out.to_pixels(pred.data, ncnn::Mat::PIXEL_GRAY);
    cv::Mat bitmap;
    const float threshold = 0.3f;
    cv::threshold(pred, bitmap, threshold * 255, 255, cv::THRESH_BINARY);
    {
        const float box_thresh = 0.6f;
        const float enlarge_ratio = 1.95f;
        const float min_size = 3 * scale;
        const int max_candidates = 1000;
        std::vector<std::vector<cv::Point>> contours;
        std::vector<cv::Vec4i> hierarchy;
        cv::findContours(bitmap, contours, hierarchy, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
        contours.resize(std::min(contours.size(), (size_t)max_candidates));
        for (size_t i = 0; i < contours.size(); i++)
        {
            const std::vector<cv::Point> &contour = contours[i];
            if (contour.size() <= 2)
                continue;
            double score = contour_score(pred, contour);
            if (score < box_thresh)
                continue;
            cv::RotatedRect rect = cv::minAreaRect(contour);
            float rect_maxwh = std::max(rect.size.width, rect.size.height);
            if (rect_maxwh < min_size)
                continue;
            int orientation = 0;
            if (rect.angle >= -30 && rect.angle <= 30 && rect.size.height > rect.size.width * 2.7)
                orientation = 1;
            if ((rect.angle <= -60 || rect.angle >= 60) && rect.size.width > rect.size.height * 2.7)
                orientation = 1;
            if (rect.angle < -30)
                rect.angle += 180;
            if (orientation == 0 && rect.angle < 30)
            {
                rect.angle += 90;
                std::swap(rect.size.width, rect.size.height);
            }
            if (orientation == 1 && rect.angle >= 60)
            {
                rect.angle -= 90;
                std::swap(rect.size.width, rect.size.height);
            }
            rect.size.height += rect.size.width * (enlarge_ratio - 1);
            rect.size.width *= enlarge_ratio;
            rect.center.x = (rect.center.x - (wpad / 2)) / scale;
            rect.center.y = (rect.center.y - (hpad / 2)) / scale;
            rect.size.width = (rect.size.width) / scale;
            rect.size.height = (rect.size.height) / scale;
            Object obj;
            obj.rect = rect;
            obj.orientation = orientation;
            obj.prob = score;
            objects.push_back(obj);
        }
    }
}

void PPOCR::recognize(const cv::Mat &bgr, Object &object)
{
    cv::Mat roi = get_rotate_crop_image(bgr, object);
    ncnn::Mat in = ncnn::Mat::from_pixels(roi.data, ncnn::Mat::PIXEL_BGR, roi.cols, roi.rows);
    const float mean_vals[3] = {127.5, 127.5, 127.5};
    const float norm_vals[3] = {1.0 / 127.5, 1.0 / 127.5, 1.0 / 127.5};
    in.substract_mean_normalize(mean_vals, norm_vals);

    ncnn::Extractor ex = ppocr_rec.create_extractor();

    ex.input("in0", in);
    ncnn::Mat out;
    ex.extract("out0", out);

    for (int i = 0; i < out.h; i++)
    {
        const float *p = out.row(i);

        int index = 0;
        float max_score = -9999.f;
        for (int j = 0; j < out.w; j++)
        {
            float score = *p++;
            if (score > max_score)
            {
                max_score = score;
                index = j;
            }
        }

        if (index <= 0)
            continue;

        Character ch;
        ch.id = index - 1;
        ch.prob = max_score;

        object.text.push_back(ch);
    }
}

extern "C" API_EXPORT PPOCR *ppocr_create(const char *det_param_data, const unsigned char *det_bin_data, const char *rec_param_data, const unsigned char *rec_bin_data)
{
    PPOCR *ppocr = new PPOCR();
    if (ppocr->init(det_param_data, det_bin_data, rec_param_data, rec_bin_data) != 0)
    {
        delete ppocr;
        return nullptr;
    }
    return ppocr;
}

extern "C" API_EXPORT void ppocr_destroy(PPOCR *ppocr)
{
    if (ppocr)
        delete ppocr;
}

extern "C" API_EXPORT const char *ppocr_detect(PPOCR *ppocr, unsigned char *img_data, int w, int h)
{
    if (!ppocr)
    {
        return nullptr;
    }

    cv::Mat rgba(h, w, CV_8UC4, img_data);
    cv::Mat bgr;
    cv::cvtColor(rgba, bgr, cv::COLOR_RGBA2BGR);

    std::vector<Object> objects;
    ppocr->detect(bgr, objects);
    for (size_t i = 0; i < objects.size(); i++)
    {
        ppocr->recognize(bgr, objects[i]);
    }

    json results_json = json::array();

    for (const auto &obj : objects)
    {
        std::string text_str;
        for (const auto &ch : obj.text)
        {
            if (ch.id >= 0 && ch.id < character_dict_size)
            {
                text_str += character_dict[ch.id];
            }
        }

        json obj_json = {
            {"prob", obj.prob},
            {"orientation", obj.orientation},
            {"rect", {{"cx", obj.rect.center.x}, {"cy", obj.rect.center.y}, {"w", obj.rect.size.width}, {"h", obj.rect.size.height}, {"angle", obj.rect.angle}}},
            {"text", text_str}};
        results_json.push_back(obj_json);
    }

    std::string result_str = results_json.dump();
    char *result_c_str = new char[result_str.length() + 1];
    strcpy(result_c_str, result_str.c_str());
    return result_c_str;
}

extern "C" API_EXPORT void ppocr_detect_free(void *ptr)
{
    delete[] (char *)ptr;
}
