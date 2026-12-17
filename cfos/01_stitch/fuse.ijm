// ============================================================================
// fuse.ijm
// ----------------------------------------------------------------------------
// Stitching step 3 of 3: fuse the stitched dataset to TIFF
// stacks. Uses BigStitcher (Hoerl et al. 2019) in Fiji.
//
// Settings:
//   bounding box      Currently Selected Views
//   downsampling      1 (full resolution)
//   interpolation     Linear
//   fusion type       Avg, Blending
//   pixel type        16-bit unsigned integer (the source is 16-bit)
//   preserve original data anisotropy  ON - keeps the acquired z sampling
//                     instead of interpolating z up to isotropic
//   input range       0 - 65535, identical for every brain so intensities
//                     are comparable between brains
//   output            Save as (compressed) TIFF stacks
//
// At downsampling 1 the fused z dimension should match the brain's acquired
// z; a value scaled by the anisotropy ratio or divided by the downsampling
// means the setting did not take.
//
// Output: BigStitcher writes <prefix>_fused_tp_0_ch_<c>.tif per channel;
// stitch.sbatch renames them to <name>_reference.tif and <name>_signal.tif
// using the reference_channel and signal_channel columns of brains.csv.
//
// The command is "Image Fusion" (Plugins > BigStitcher > General), not
// "Fuse dataset ...".
//
// TEMPLATE - not run directly. stitch.sbatch substitutes the @@TOKENS@@ and
// runs a generated copy (values cannot be passed with --run: SciJava rejects
// the "/" in absolute paths).
// ============================================================================

xml    = "@@XML@@";
outdir = "@@OUTDIR@@";
prefix = "@@PREFIX@@";
ds     = "@@DOWNSAMPLING@@";

if (!File.exists(xml)) exit("XML not found: " + xml);
if (!File.isDirectory(outdir))
    exit("output directory does not exist: " + outdir +
         "\nCreate it first - BigStitcher treats a missing path as a filename prefix.");

print("=== fuse ===");
print("  xml         : " + xml);
print("  outdir      : " + outdir);
print("  prefix      : " + prefix);
print("  downsampling: " + ds);
print("  started     : " + timestamp());

run("Image Fusion",
    "select=[" + xml + "]" +
    " process_angle=[All angles]" +
    " process_channel=[All channels]" +
    " process_illumination=[All illuminations]" +
    " process_tile=[All tiles]" +
    " process_timepoint=[All Timepoints]" +
    " bounding_box=[Currently Selected Views]" +
    " downsampling=" + ds +
    " interpolation=[Linear Interpolation]" +
    " fusion_type=[Avg, Blending]" +
    " pixel_type=[16-bit unsigned integer]" +
    " interest_points_for_non_rigid=[-= Disable Non-Rigid =-]" +
    " preserve_original" +
    " produce=[Each timepoint & channel]" +
    " fused_image=[Save as (compressed) TIFF stacks]" +
    " define_input=[Auto-load from input data (values shown below)]" +
    " min=0" +
    " max=65535" +
    " output_file_directory=[" + outdir + "]" +
    " filename_addition=[" + prefix + "]");

print("  finished: " + timestamp());
File.saveString("fuse ok " + timestamp(), outdir + "/_fuse_done.txt");

print("=== fuse complete ===");
eval("script", "System.exit(0);");


function timestamp() {
    getDateAndTime(y, mo, dow, d, h, mi, s, ms);
    return "" + y + "-" + IJ.pad(mo+1,2) + "-" + IJ.pad(d,2) + " " +
           IJ.pad(h,2) + ":" + IJ.pad(mi,2) + ":" + IJ.pad(s,2);
}
