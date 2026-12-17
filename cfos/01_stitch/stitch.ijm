// ============================================================================
// stitch.ijm
// ----------------------------------------------------------------------------
// Stitching step 2 of 3: calculate pairwise shifts, filter
// links, optimize globally. Uses BigStitcher (Hoerl et al. 2019) in Fiji.
// Operates on the XML written by define_resave.ijm, on downsampled pyramid
// levels, so it takes minutes.
//
// Settings:
//   method            Phase Correlation (expert grouping)
//   downsampling      chosen per brain by stitch.sbatch so the downsampled
//                     voxel is roughly isotropic (e.g. 4 x, 4 y, 1 z)
//   peaks to check    5
//   minimal overlap   0 (use metadata overlap)
//   subpixel accuracy on
//   channels          group, then AVERAGE
//   illuminations     group
//   tiles             compare
//   filter            min R 0.5, max shift 100 / 100 / 30 px
//   optimization      Two-Round, handle unconnected tiles,
//                     remove wrong links RELAXED (5.0x / 7.0px)
//   fixed view        tile 0 (both channels)
//
// TEMPLATE - not run directly. stitch.sbatch substitutes the @@TOKENS@@ and
// runs a generated copy (values cannot be passed with --run: SciJava rejects
// the "/" in absolute paths).
// ============================================================================

xml        = "@@XML@@";
dsX        = "@@DS_X@@";
dsY        = "@@DS_Y@@";
dsZ        = "@@DS_Z@@";
minR       = "@@MIN_R@@";
maxShiftXY = "@@MAX_SHIFT_XY@@";
maxShiftZ  = "@@MAX_SHIFT_Z@@";
workdir    = "@@WORKDIR@@";

if (!File.exists(xml)) exit("XML not found: " + xml);

print("=== stitch ===");
print("  xml         : " + xml);
print("  downsampling: " + dsX + " / " + dsY + " / " + dsZ);
print("  min R       : " + minR);
print("  max shift   : " + maxShiftXY + " / " + maxShiftXY + " / " + maxShiftZ);
print("  started     : " + timestamp());

// ---- 1. pairwise shifts ----------------------------------------------------
print("  [1/3] calculating pairwise shifts...");
run("Calculate pairwise shifts ...",
    "select=[" + xml + "]" +
    " process_angle=[All angles]" +
    " process_channel=[All channels]" +
    " process_illumination=[All illuminations]" +
    " process_tile=[All tiles]" +
    " process_timepoint=[All Timepoints]" +
    " method=[Phase Correlation]" +
    " show_expert_grouping_options" +
    " how_to_treat_timepoints=[treat individually]" +
    " how_to_treat_channels=group" +
    " how_to_treat_illuminations=group" +
    " how_to_treat_angles=[treat individually]" +
    " how_to_treat_tiles=compare" +
    " channels=[Average Channels]" +
    " downsample_in_x=" + dsX +
    " downsample_in_y=" + dsY +
    " downsample_in_z=" + dsZ +
    " number_of_peaks_to_check=5" +
    " minimal_overlap=0" +
    " subpixel_accuracy");

// ---- 2. filter links -------------------------------------------------------
print("  [2/3] filtering pairwise links...");
run("Filter pairwise shifts ...",
    "select=[" + xml + "]" +
    " filter_by_link_quality" +
    " min_r=" + minR +
    " max_r=1" +
    " filter_by_shift_in_each_dimension" +
    " max_shift_in_x=" + maxShiftXY +
    " max_shift_in_y=" + maxShiftXY +
    " max_shift_in_z=" + maxShiftZ);

// ---- 3. global optimization ------------------------------------------------
print("  [3/3] optimizing globally...");
run("Optimize globally and apply shifts ...",
    "select=[" + xml + "]" +
    " process_angle=[All angles]" +
    " process_channel=[All channels]" +
    " process_illumination=[All illuminations]" +
    " process_tile=[All tiles]" +
    " process_timepoint=[All Timepoints]" +
    " relative=2.500" +
    " absolute=3.500" +
    " global_optimization_strategy=[Two-Round: Handle unconnected tiles, remove wrong links RELAXED (5.0x / 7.0px)]" +
    " show_expert_grouping_options" +
    " how_to_treat_timepoints=[treat individually]" +
    " how_to_treat_channels=group" +
    " how_to_treat_illuminations=group" +
    " how_to_treat_angles=[treat individually]" +
    " how_to_treat_tiles=compare" +
    " fix_group_0-0,");

print("  finished: " + timestamp());
print("=== stitch complete ===");
print("");
print("CHECK THE LOG ABOVE for the global optimization summary. You want:");
print("  - 'all views are connected' (single group after round one)");
print("  - shifts in the tens of pixels, not hundreds");
print("  - non-identity transforms for all setups except the fixed reference");

File.saveString("stitch ok " + timestamp(), workdir + "/_stitch_done.txt");

eval("script", "System.exit(0);");


function timestamp() {
    getDateAndTime(y, mo, dow, d, h, mi, s, ms);
    return "" + y + "-" + IJ.pad(mo+1,2) + "-" + IJ.pad(d,2) + " " +
           IJ.pad(h,2) + ":" + IJ.pad(mi,2) + ":" + IJ.pad(s,2);
}
