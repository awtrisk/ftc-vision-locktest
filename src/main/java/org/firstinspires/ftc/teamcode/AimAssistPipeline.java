/*
 *   Phase 1 — detects a brightly-colored target via HSV thresholding (customizable hsv)
 *   Phase 2 — runs a Proportional (P) controller to compute motor powers
 *   Phase 3 — renders a HUD overlay
 */

package org.firstinspires.ftc.teamcode;

import org.firstinspires.ftc.robotcore.external.Telemetry;
import org.opencv.core.Core;
import org.opencv.core.Mat;
import org.opencv.core.MatOfPoint;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;
import org.opencv.imgproc.Moments;
import org.openftc.easyopencv.OpenCvPipeline;

import java.util.ArrayList;
import java.util.List;

public class AimAssistPipeline extends OpenCvPipeline {

    // HSV bounds, tune to color needed
    public Scalar hsvLower = new Scalar(2, 100, 50);
    public Scalar hsvUpper = new Scalar(18, 255, 255);

    public double Kp = 0.005;

    // min contour area for targeting (px^2)
    public double minContourArea = 300;

    // simulations, range is [-1.0, 1.0]
    public double simDrive = 0.0;
    public double simTurn = 0.0; // -ve left, +ve right
    public boolean aimAssistEngaged = false;

    enum Stage {
        HUD,         // Full HUD overlay on the raw frame
        HSV,         // HSV-converted image
        MASK,        // Binary threshold mask
        RAW          // Unprocessed camera feed
    }

    private Stage currentStage = Stage.HUD;
    private final Stage[] stages = Stage.values();

    @Override
    public void onViewportTapped() {
        int next = (currentStage.ordinal() + 1) % stages.length;
        currentStage = stages[next];
    }

    // no unneeded continual heap allocs
    private final Mat hsvMat       = new Mat();
    private final Mat maskMat      = new Mat();
    private final Mat morphMat     = new Mat();
    private final Mat hierarchy    = new Mat();
    private final Mat hudFrame     = new Mat();

    // morphology (to be reused)
    private final Mat erodeKernel  = Imgproc.getStructuringElement(
            Imgproc.MORPH_RECT, new Size(5, 5));
    private final Mat dilateKernel = Imgproc.getStructuringElement(
            Imgproc.MORPH_RECT, new Size(5, 5));

    private static final Scalar COLOR_CYAN        = new Scalar(0,   255, 255);
    private static final Scalar COLOR_GREEN       = new Scalar(0,   255, 0);
    private static final Scalar COLOR_RED         = new Scalar(255, 60,  60);
    private static final Scalar COLOR_ORANGE      = new Scalar(255, 165, 0);
    private static final Scalar COLOR_WHITE       = new Scalar(255, 255, 255);
    private static final Scalar COLOR_DARK_PANEL  = new Scalar(0,   0,   0);
    private static final Scalar COLOR_YELLOW      = new Scalar(255, 255, 0);

    // read from opmode thread

    private volatile boolean targetLocked = false;
    private volatile int     targetsFound = 0;
    private volatile double  leftMotorPower  = 0.0;
    private volatile double  rightMotorPower = 0.0;
    private volatile double  errorPx         = 0.0;
    private volatile double  centroidX       = 0.0;
    private volatile double  centroidY       = 0.0;

    private final List<Rect>  targetBoxes     = new ArrayList<>();
    private final List<Point> targetCentroids = new ArrayList<>();

    private final Telemetry telemetry;

    public AimAssistPipeline(Telemetry telemetry) {
        this.telemetry = telemetry;
    }

    @Override
    public Mat processFrame(Mat input) {

        int frameW = input.cols();
        int frameH = input.rows();
        double centerX = frameW / 2.0;
        double centerY = frameH / 2.0;

        Imgproc.cvtColor(input, hsvMat, Imgproc.COLOR_RGB2HSV);
        Core.inRange(hsvMat, hsvLower, hsvUpper, maskMat); // isolate

        // erode then dilate (open) to remove noise (morpho)
        Imgproc.erode(maskMat, morphMat, erodeKernel, new Point(-1, -1), 2);
        Imgproc.dilate(morphMat, morphMat, dilateKernel, new Point(-1, -1), 2);

        List<MatOfPoint> contours = new ArrayList<>();
        Imgproc.findContours(morphMat, contours, hierarchy,
                Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE);

        targetBoxes.clear();
        targetCentroids.clear();
        int primaryIdx = -1;
        double bestArea = 0;

        for (MatOfPoint c : contours) {
            double area = Imgproc.contourArea(c);
            if (area > minContourArea) {
                Rect box = Imgproc.boundingRect(c);
                Moments m = Imgproc.moments(c);
                if (m.m00 > 0) {
                    double cx = m.m10 / m.m00;
                    double cy = m.m01 / m.m00;
                    targetBoxes.add(box);
                    targetCentroids.add(new Point(cx, cy));
                    if (area > bestArea) {
                        bestArea = area;
                        primaryIdx = targetBoxes.size() - 1;
                    }
                }
            }
        }

        targetsFound = targetBoxes.size();

        // lock to biggest
        if (primaryIdx >= 0) {
            centroidX = targetCentroids.get(primaryIdx).x;
            centroidY = targetCentroids.get(primaryIdx).y;
            targetLocked = true;
        } else {
            targetLocked = false;
        }

        if (targetLocked) {
            errorPx = centroidX - centerX;
        } else {
            errorPx = 0;
        }

        // driver input + aim assist (opt)
        double drive = clamp(simDrive, -1.0, 1.0);
        double turn;

        if (aimAssistEngaged && targetLocked) {
            // AIM-ASSIST: P-controller overrides manual turning
            turn = errorPx * Kp;
        } else {
            // MANUAL: driver controls turning
            turn = clamp(simTurn, -1.0, 1.0);
        }

        leftMotorPower  = clamp(drive + turn, -1.0, 1.0);
        rightMotorPower = clamp(drive - turn, -1.0, 1.0);

        // always render the HUD onto a copy so other stages stay clean
        input.copyTo(hudFrame);

	// crosshair render
        Imgproc.line(hudFrame,
                new Point(0, centerY), new Point(frameW, centerY),
                COLOR_CYAN, 1);
        Imgproc.line(hudFrame,
                new Point(centerX, 0), new Point(centerX, frameH),
                COLOR_CYAN, 1);
        Imgproc.circle(hudFrame, new Point(centerX, centerY), 15,
                COLOR_CYAN, 2);
        Imgproc.circle(hudFrame, new Point(centerX, centerY), 3,
                COLOR_CYAN, -1);
        int bracketLen = 30;
        int margin = 20;
        drawCornerBrackets(hudFrame, margin, margin,
                frameW - margin, frameH - margin, bracketLen, COLOR_CYAN);

        // draw bound box
        for (int i = 0; i < targetBoxes.size(); i++) {
            Rect box = targetBoxes.get(i);
            Point ctr = targetCentroids.get(i);
            boolean isPrimary = targetLocked
                    && ctr.x == centroidX && ctr.y == centroidY;

            Scalar boxColor = isPrimary ? COLOR_GREEN : COLOR_CYAN;
            int thickness = isPrimary ? 2 : 1;

            Imgproc.rectangle(hudFrame,
                    new Point(box.x, box.y),
                    new Point(box.x + box.width, box.y + box.height),
                    boxColor, thickness);

            Imgproc.circle(hudFrame, ctr, isPrimary ? 6 : 4,
                    boxColor, -1);

            if (!isPrimary) {
                Imgproc.putText(hudFrame,
                        "#" + (i + 1),
                        new Point(box.x, box.y - 5),
                        Imgproc.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_CYAN, 1);
            }
        }

        if (targetLocked) {
            Imgproc.line(hudFrame,
                    new Point(centerX, centerY),
                    new Point(centroidX, centroidY),
                    COLOR_ORANGE, 1);
        }

        Scalar statusColor;
        String statusText;
        String modeText;

        if (aimAssistEngaged) {
            modeText = "AIM-ASSIST";
            if (targetLocked) {
                if (Math.abs(errorPx) < 15) {
                    statusText  = "[SYSTEM LOCKED]";
                    statusColor = COLOR_GREEN;
                } else {
                    statusText  = "[TRACKING]";
                    statusColor = COLOR_ORANGE;
                }
            } else {
                statusText  = "[NO TARGET]";
                statusColor = COLOR_RED;
            }
        } else {
            modeText = "MANUAL";
            if (targetLocked) {
                statusText  = "[TARGET VISIBLE]";
                statusColor = COLOR_CYAN;
            } else {
                statusText  = "[NO TARGET]";
                statusColor = COLOR_RED;
            }
        }

        Imgproc.rectangle(hudFrame,
                new Point(8, 8),
                new Point(340, 175),
                COLOR_DARK_PANEL, -1);
        Imgproc.rectangle(hudFrame,
                new Point(8, 8),
                new Point(340, 175),
                statusColor, 1);

        Imgproc.putText(hudFrame, statusText,
                new Point(15, 32),
                Imgproc.FONT_HERSHEY_SIMPLEX, 0.65, statusColor, 2);

        Imgproc.putText(hudFrame,
                String.format("L-Motor: %+.2f | R-Motor: %+.2f",
                        leftMotorPower, rightMotorPower),
                new Point(15, 58),
                Imgproc.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_WHITE, 1);

        Imgproc.putText(hudFrame,
                String.format("Error: %.0fpx", errorPx),
                new Point(15, 82),
                Imgproc.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_WHITE, 1);

        Imgproc.putText(hudFrame,
                targetLocked
                    ? String.format("Target: (%.0f, %.0f)", centroidX, centroidY)
                    : "Target: ---",
                new Point(15, 106),
                Imgproc.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_WHITE, 1);

        Imgproc.putText(hudFrame,
                "Mode: " + modeText,
                new Point(15, 130),
                Imgproc.FONT_HERSHEY_SIMPLEX, 0.48,
                aimAssistEngaged ? COLOR_YELLOW : COLOR_CYAN, 1);

        Imgproc.putText(hudFrame,
                String.format("Drive: %+.1f  Turn: %+.1f", drive, turn),
                new Point(15, 148),
                Imgproc.FONT_HERSHEY_SIMPLEX, 0.40, COLOR_WHITE, 1);

        Imgproc.putText(hudFrame,
                "Targets: " + targetsFound + " found",
                new Point(15, 166),
                Imgproc.FONT_HERSHEY_SIMPLEX, 0.40,
                targetsFound >= 4 ? COLOR_GREEN : COLOR_ORANGE, 1);

        Imgproc.putText(hudFrame,
                "Stage: " + currentStage.name(),
                new Point(frameW - 180, frameH - 15),
                Imgproc.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_CYAN, 1);

        telemetry.addData("[Mode]", modeText);
        telemetry.addData("[Status]", statusText);
        telemetry.addData("[Targets]", targetsFound);
        telemetry.addData("[Error px]", "%.1f", errorPx);
        telemetry.addData("[L-Motor]", "%+.2f", leftMotorPower);
        telemetry.addData("[R-Motor]", "%+.2f", rightMotorPower);
        telemetry.addData("[Drive]", "%+.1f", drive);
        telemetry.addData("[Turn]", "%+.1f", turn);
        if (targetLocked) {
            telemetry.addData("[Target]", "(%.0f, %.0f)", centroidX, centroidY);
        }
        telemetry.addData("[Stage]", currentStage.name());
        telemetry.addData("[Kp]", "%.4f", Kp);
        telemetry.update();

        switch (currentStage) {
            case HSV:  return hsvMat;
            case MASK: return morphMat;
            case RAW:  return input;
            case HUD:
            default:   return hudFrame;
        }
    }

    // Clamp a value between min and max.
    private static double clamp(double val, double min, double max) {
        return Math.max(min, Math.min(max, val));
    }

    // Draw corner brackets around a rectangular region.
    private static void drawCornerBrackets(Mat frame,
            int x1, int y1, int x2, int y2, int len, Scalar color) {
        // Top-left
        Imgproc.line(frame, new Point(x1, y1), new Point(x1 + len, y1), color, 2);
        Imgproc.line(frame, new Point(x1, y1), new Point(x1, y1 + len), color, 2);
        // Top-right
        Imgproc.line(frame, new Point(x2, y1), new Point(x2 - len, y1), color, 2);
        Imgproc.line(frame, new Point(x2, y1), new Point(x2, y1 + len), color, 2);
        // Bottom-left
        Imgproc.line(frame, new Point(x1, y2), new Point(x1 + len, y2), color, 2);
        Imgproc.line(frame, new Point(x1, y2), new Point(x1, y2 - len), color, 2);
        // Bottom-right
        Imgproc.line(frame, new Point(x2, y2), new Point(x2 - len, y2), color, 2);
        Imgproc.line(frame, new Point(x2, y2), new Point(x2, y2 - len), color, 2);
    }

    // get from opmode thread, publics

    public boolean isTargetLocked()   { return targetLocked;   }
    public double  getLeftMotorPower() { return leftMotorPower; }
    public double  getRightMotorPower(){ return rightMotorPower;}
    public double  getErrorPx()        { return errorPx;        }
    public double  getCentroidX()      { return centroidX;      }
    public double  getCentroidY()      { return centroidY;      }
}
