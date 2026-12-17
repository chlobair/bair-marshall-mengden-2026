// ============================================================================
// define_resave.ijm
// ----------------------------------------------------------------------------
// Stitching step 1 of 3: define a BigStitcher dataset from the raw
// acquisition (any format Bio-Formats reads, e.g. a tiled CZI) and re-save it
// as a multiresolution dataset. Uses BigStitcher (Hoerl et
// al. 2019) in Fiji. This is the expensive step.
//
// Settings:
//   loader              Automatic Loader (Bioformats based)
//   series are          Tiles
//   voxel size          from metadata (not overridden)
//   move to grid        do not move (use metadata stage coordinates)
//   subsampling         {1,1,1},{2,2,1},{4,4,1},{8,8,2},{16,16,4}
//   chunk sizes         {32,32,4},{32,16,8},{16,16,16},{16,16,16},{16,16,16}
//   compression         off
//
// TEMPLATE - not run directly. stitch.sbatch substitutes the @@TOKENS@@ below
// and runs the generated copy headlessly; the copy is kept in the brain's work
// directory as the record of what ran. (Values cannot be passed with --run:
// SciJava rejects the "/" in absolute paths.)
//
// outdir must already exist - BigStitcher treats a non-existent path as a
// filename prefix and writes to the parent directory instead.
// ============================================================================

raw    = "@@RAW@@";
outdir = "@@OUTDIR@@";
name   = "@@NAME@@";

if (!File.exists(raw))    exit("raw acquisition not found: " + raw);
if (!File.isDirectory(outdir))
    exit("output directory does not exist: " + outdir +
         "\nCreate it first - BigStitcher will otherwise use it as a filename prefix.");

xmlName = name + ".xml";

print("=== define + resave ===");
print("  raw    : " + raw);
print("  outdir : " + outdir);
print("  xml    : " + xmlName);
print("  started: " + timestamp());

// ---- define dataset --------------------------------------------------------
run("BigStitcher",
    "select=define" +
    " define_dataset=[Automatic Loader (Bioformats based)]" +
    " project_filename=[" + xmlName + "]" +
    " path=[" + raw + "]" +
    " exclude=10" +
    " bioformats_series_are?=Tiles" +
    " move_tiles_to_grid_(per_angle)?=[Do not move Tiles to Grid (use Metadata if available)]" +
    " how_to_load_images=[Re-save as multiresolution HDF5]" +
    " load_raw_data_virtually" +
    " metadata_save_path=[" + outdir + "]" +
    " image_data_save_path=[" + outdir + "]" +
    " check_stack_sizes" +
    " subsampling_factors=[{ {1,1,1}, {2,2,1}, {4,4,1}, {8,8,2}, {16,16,4} }]" +
    " hdf5_chunk_sizes=[{ {32,32,4}, {32,16,8}, {16,16,16}, {16,16,16}, {16,16,16} }]" +
    " timepoints_per_partition=1" +
    " setups_per_partition=0" +
    " use_deflate_compression=false" +
    " export_path=[" + outdir + "/" + name + "]");

print("  finished: " + timestamp());

// ---- verify ----------------------------------------------------------------
xmlPath = outdir + "/" + xmlName;
if (!File.exists(xmlPath))
    exit("FAILED: expected XML not written at " + xmlPath);

print("  xml written: " + xmlPath);
// Sentinel: the wrapper checks for this before reporting success, because a
// macro that never ran looks identical to one that succeeded.
File.saveString("resave ok " + timestamp(), outdir + "/_resave_done.txt");

print("=== resave complete ===");
eval("script", "System.exit(0);");


function timestamp() {
    getDateAndTime(y, mo, dow, d, h, mi, s, ms);
    return "" + y + "-" + IJ.pad(mo+1,2) + "-" + IJ.pad(d,2) + " " +
           IJ.pad(h,2) + ":" + IJ.pad(mi,2) + ":" + IJ.pad(s,2);
}
