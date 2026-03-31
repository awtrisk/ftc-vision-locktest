/*
 * Aim-Assist Co-Pilot — TeleOp OpMode
 *
 * Uses AimAssistPipeline for vision-guided aim-assist.
 *
 * uncomment DcMotor calls when on phys. robot
 */

package org.firstinspires.ftc.teamcode;

import com.qualcomm.robotcore.eventloop.opmode.LinearOpMode;
import com.qualcomm.robotcore.eventloop.opmode.TeleOp;
import com.qualcomm.robotcore.util.ElapsedTime;

// ROBOT ONLY
// import com.qualcomm.robotcore.hardware.DcMotor;

import org.firstinspires.ftc.robotcore.external.hardware.camera.WebcamName;
import org.openftc.easyopencv.OpenCvCamera;
import org.openftc.easyopencv.OpenCvCameraFactory;
import org.openftc.easyopencv.OpenCvCameraRotation;
import org.openftc.easyopencv.OpenCvWebcam;

@TeleOp(name = "Aim-Assist Co-Pilot", group = "Concept")
public class AimAssistTeleOp extends LinearOpMode {
    // ROBOT ONLY
    // private DcMotor leftDrive  = null;
    // private DcMotor rightDrive = null;

    private OpenCvWebcam webcam       = null;
    private AimAssistPipeline pipeline = null;
    private final ElapsedTime runtime = new ElapsedTime();

    private static final int CAMERA_WIDTH  = 640;
    private static final int CAMERA_HEIGHT = 480;

    @Override
    public void runOpMode() {

        // ROBOT ONLY
        // leftDrive  = hardwareMap.get(DcMotor.class, "left_drive");
        // rightDrive = hardwareMap.get(DcMotor.class, "right_drive");
        // leftDrive.setDirection(DcMotor.Direction.REVERSE);
        // rightDrive.setDirection(DcMotor.Direction.FORWARD);

        webcam = OpenCvCameraFactory.getInstance()
                .createWebcam(hardwareMap.get(WebcamName.class, "Webcam 1"));

        pipeline = new AimAssistPipeline(telemetry);
        webcam.setPipeline(pipeline);

        webcam.openCameraDeviceAsync(new OpenCvCamera.AsyncCameraOpenListener() {
            @Override
            public void onOpened() {
                webcam.startStreaming(CAMERA_WIDTH, CAMERA_HEIGHT,
                        OpenCvCameraRotation.UPRIGHT);
            }

            @Override
            public void onError(int errorCode) {
                telemetry.addData("[Camera Error]", errorCode);
                telemetry.update();
            }
        });

        telemetry.addLine("=== AIM-ASSIST CO-PILOT ===");
        telemetry.addLine("Use the Variable Tuner to control:");
        telemetry.addLine("  simDrive / simTurn / aimAssistEngaged");
        telemetry.addData(">", "Waiting for START...");
        telemetry.update();

        waitForStart();
        runtime.reset();

        // Debounce flag for stage toggle
        boolean prevRightBumper = false;

        while (opModeIsActive()) {
            if (Math.abs(gamepad1.left_stick_y) > 0.05) {
                pipeline.simDrive = -gamepad1.left_stick_y;
            }
            if (Math.abs(gamepad1.right_stick_x) > 0.05) {
                pipeline.simTurn = gamepad1.right_stick_x;
            }
            if (gamepad1.left_bumper) {
                pipeline.aimAssistEngaged = true;
            }

            if (gamepad1.right_bumper && !prevRightBumper) {
                pipeline.onViewportTapped();
            }
            prevRightBumper = gamepad1.right_bumper;

            // robot only
            // leftDrive.setPower(pipeline.getLeftMotorPower());
            // rightDrive.setPower(pipeline.getRightMotorPower());

            telemetry.addLine("=== AIM-ASSIST CO-PILOT ===");
            telemetry.addData("[Runtime]", "%.1f s", runtime.seconds());
            telemetry.addData("[L-Motor]", "%+.2f", pipeline.getLeftMotorPower());
            telemetry.addData("[R-Motor]", "%+.2f", pipeline.getRightMotorPower());
            telemetry.addData("[Locked]",  pipeline.isTargetLocked());
            telemetry.addData("[Error px]", "%.0f", pipeline.getErrorPx());
            telemetry.update();

            sleep(20);
        }

        // cleanup, release memory
        webcam.stopStreaming();
    }
}
