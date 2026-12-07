// Writes the coordinates (with their guard cells) of the mesh in the input.
// See test_bxy_guard_cells.py

#include "bout/bout.hxx"
#include "bout/globals.hxx"
#include "bout/mesh.hxx"
#include "bout/options.hxx"
#include "bout/options_io.hxx"

int main(int argc, char** argv) {
  BoutInitialise(argc, argv);
  {
    // Creates the coordinates, which read Bxy from the grid file
    bout::globals::mesh->getCoordinates();
    Options dump;
    bout::writeDefaultOutputFile(dump);
  }
  BoutFinalise();
  return 0;
}
