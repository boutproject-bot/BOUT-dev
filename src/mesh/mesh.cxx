#include "bout/assert.hxx"
#include <bout/array.hxx>
#include <bout/boundary_region.hxx>
#include <bout/bout_types.hxx>
#include <bout/boutcomm.hxx>
#include <bout/boutexception.hxx>
#include <bout/build_defines.hxx>
#include <bout/coordinates.hxx>
#include <bout/derivs.hxx>
#include <bout/field2d.hxx>
#include <bout/field3d.hxx>
#include <bout/field_data.hxx>
#include <bout/fieldgroup.hxx>
#include <bout/generic_factory.hxx>
#include <bout/globals.hxx>
#include <bout/griddata.hxx>
#include <bout/mesh.hxx>
#include <bout/msg_stack.hxx>
#include <bout/openmpwrap.hxx>
#include <bout/options.hxx>
#include <bout/output.hxx>
#include <bout/petsc_operators.hxx>
#include <bout/region.hxx>
#include <bout/sys/gettext.hxx>
#include <bout/sys/range.hxx>
#include <bout/unused.hxx>
#include <bout/utils.hxx>
#include <bout/vector2d.hxx>
#include <bout/vector3d.hxx>

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "impls/bout/boutmesh.hxx"

namespace fs = std::filesystem;

MeshFactory::ReturnType MeshFactory::create(Options* options,
                                            GridDataSource* source) const {
  return create(getType(options), options, source);
}

MeshFactory::ReturnType MeshFactory::create(const std::string& type, Options* options,
                                            GridDataSource* source) const {
  if (source != nullptr) {
    return Factory::create(type, source, options);
  }

  if (options == nullptr) {
    options = Options::getRoot()->getSection(section_name);
  }

  if (options->isSet("file") or Options::root().isSet("grid")) {
    // Specified mesh file
    if (Options::root().isSet("grid")) {
      output_warn.write("Setting `grid` is deprecated. Please set `mesh:file` instead.");
    }
    const auto grid_name1 = Options::root()["grid"].withDefault("");
    const auto grid_name = (*options)["file"].withDefault(grid_name1);
    if (options->isSet("file") and Options::root().isSet("grid")) {
      if (grid_name1 != grid_name) {
        throw BoutException(
            "Mismatch in grid names - specified `{:s}` in grid and `{:s} in "
            "mesh:file!\nPlease specify only one name or ensure they are the same!",
            grid_name1, grid_name);
      }
    }

    // Resolve mesh files relative to datadir first, then the current directory.
    const auto datadir = fs::path(Options::root()["datadir"].withDefault("data"));
    const auto grid_path = fs::path(grid_name);
    auto full_path = datadir / grid_path;

    const bool full_path_exists = fs::exists(full_path);
    const bool grid_path_exists = fs::exists(grid_path);

    if (full_path_exists and grid_path_exists and !fs::equivalent(full_path, grid_path)) {
      throw BoutException(
          "Ambiguous grid file path `{:s}`: found both `{:s}` (relative to "
          "`datadir`) and `{:s}` (relative to the current working directory).\n"
          "Please specify an explicit path.",
          grid_name, full_path.string(), grid_path.string());
    }

    if (!full_path_exists and !grid_path_exists) {
      throw BoutException(
          "Could not find grid file `{:s}`.\n"
          "Looked for `{:s}` (relative to `datadir`) and `{:s}` (relative to "
          "the current working directory).",
          grid_name, full_path.string(), grid_path.string());
    }

    const auto resolved_path = full_path_exists ? full_path : grid_path;

    output << "\nGetting grid data from file " << resolved_path << "\n";

    // Create a grid file
    source = static_cast<GridDataSource*>(new GridFile(resolved_path));
  } else {
    output << "\nGetting grid data from options\n";
    source = static_cast<GridDataSource*>(new GridFromOptions(options));
  }

  return Factory::create(type, source, options);
}

Mesh* Mesh::create(GridDataSource* s, Options* opt) {
  return MeshFactory::getInstance().create(opt, s).release();
}

Mesh* Mesh::create(Options* opt) { return create(nullptr, opt); }

Mesh::Mesh(GridDataSource* s, Options* opt)
    : source(s), options(opt == nullptr ? Options::getRoot()->getSection("mesh") : opt),
      calcParallelSlices_on_communicate(
          (*options)["calcParallelSlices_on_communicate"]
              .doc("Calculate parallel slices on all communicated fields")
              .withDefault(true)),
      maxregionblocksize((*options)["maxregionblocksize"]
                             .doc("(Advanced) Sets the maximum size of continguous "
                                  "blocks when creating Regions")
                             .withDefault(MAXREGIONBLOCKSIZE)),
      StaggerGrids(
          (*options)["staggergrids"]
              .doc("Enable staggered grids. By default, all variables are cell centred")
              .withDefault(false)),
      include_corner_cells(
          (*options)["include_corner_cells"]
              .doc("Communicate corner guard and boundary cells. Can be set "
                   "to false if you are sure that you will not need these "
                   "cells, for mixed derivatives D2DXDY (or anything else), "
                   "for example if your grid has orthogonal x- and "
                   "y-directions. This might slightly reduce communication "
                   "time.")
              .withDefault(true)),
      exchange_y_guards(not isUnstructured()) {

  if (s == nullptr) {
    throw BoutException("GridDataSource passed to Mesh::Mesh() is NULL");
  }

  derivs_init(options); // in index_derivs.cxx for now
}

Mesh::~Mesh() {
#if BOUT_HAS_PETSC
  // Cached PETSc operators refer to this mesh
  PetscOperators::Cache::release(this);
#endif
  delete source;
}

/**************************************************************************
 * Functions for reading data from external sources
 *
 * These functions are delegated to a GridDataSource object,
 * which may then read from a file, options, or other sources.
 **************************************************************************/

namespace {
// Wrapper for writing nicely to the screen
template <class T>
void warn_default_used(const T& value, const std::string& name) {
  output_warn << "\tWARNING: Mesh has no source. Setting '" << name << "' = " << value
              << std::endl;
}
} // namespace

int Mesh::get(std::string& sval, const std::string& name, const std::string& def) {
  TRACE("Mesh::get(sval, {:s})", name);

  if (source == nullptr) {
    warn_default_used(def, name);
    sval = def;
    return true;
  }

  return !source->get(this, sval, name, def);
}

int Mesh::get(int& ival, const std::string& name, int def) {
  TRACE("Mesh::get(ival, {:s})", name);

  if (source == nullptr) {
    warn_default_used(def, name);
    ival = def;
    return true;
  }

  return !source->get(this, ival, name, def);
}

int Mesh::get(BoutReal& rval, const std::string& name, BoutReal def) {
  TRACE("Mesh::get(rval, {:s})", name);

  if (source == nullptr) {
    warn_default_used(def, name);
    rval = def;
    return true;
  }

  return !source->get(this, rval, name, def);
}

int Mesh::get(bool& bval, const std::string& name, bool def) {
  TRACE("Mesh::get(bval, {:s})", name);

  if (source == nullptr) {
    warn_default_used(def, name);
    bval = def;
    return 1;
  }

  int bval_as_int = 0;
  const bool success = source->get(this, bval_as_int, name, int(def));
  bval = bool(bval_as_int);
  return success ? 0 : 1;
}

int Mesh::get(Array<int>& var, const std::string& name) {
  if (source == nullptr) {
    return 1;
  }
  return source->get(var, name) ? 0 : 1;
}

int Mesh::get(Array<BoutReal>& var, const std::string& name) {
  if (source == nullptr) {
    return 1;
  }
  return source->get(var, name) ? 0 : 1;
}

int Mesh::get(std::vector<int>& var, const std::string& name, int len, int offset) {
  if (source == nullptr) {
    return 1;
  }
  return source->get(this, var, name, len, offset) ? 0 : 1;
}

int Mesh::get(std::vector<BoutReal>& var, const std::string& name, int len, int offset) {
  if (source == nullptr) {
    return 1;
  }
  return source->get(this, var, name, len, offset) ? 0 : 1;
}

int Mesh::get(Field2D& var, const std::string& name, BoutReal def, bool communicate,
              CELL_LOC location) {
  TRACE("Loading 2D field: Mesh::get(Field2D, {:s})", name);

  if (source == nullptr or !source->get(this, var, name, def, location)) {
    // set val to default in source==nullptr too:
    var = def;
    var.setLocation(location);
    return 1;
  }

  // Communicate to get guard cell data
  if (communicate) {
    Mesh::communicate(var);
  }

  // Check that the data is valid
  checkData(var);

  return 0;
}

int Mesh::get(Field3D& var, const std::string& name, BoutReal def, bool communicate,
              CELL_LOC location) {
  TRACE("Loading 3D field: Mesh::get(Field3D, {:s})", name);

  if (source == nullptr or !source->get(this, var, name, def, location)) {
    // set val to default in source==nullptr too:
    var = def;
    var.setLocation(location);
    return 1;
  }

  // Communicate to get guard cell data
  if (communicate) {
    Mesh::communicate(var);
  }

  // Check that the data is valid
  checkData(var);

  return 0;
}

int Mesh::get(FieldPerp& var, const std::string& name, BoutReal def,
              bool UNUSED(communicate), CELL_LOC location) {
  TRACE("Loading FieldPerp: Mesh::get(FieldPerp, {:s})", name);

  if (source == nullptr or !source->get(this, var, name, def, location)) {
    // set val to default in source==nullptr too:
    var = def;
    var.setLocation(location);
    return 1;
  }

  int yindex = var.getIndex();
  if (yindex >= 0 and yindex < var.getMesh()->LocalNy) {
    // Communicate to get guard cell data
    Mesh::communicate(var);

    // Check that the data is valid
    checkData(var);
  }

  return 0;
}

/**************************************************************************
 * Data get routines
 **************************************************************************/

int Mesh::get(Vector2D& var, const std::string& name, BoutReal def, bool communicate) {
  TRACE("Loading 2D vector: Mesh::get(Vector2D, {:s})", name);

  if (var.covariant) {
    output << _("\tReading covariant vector ") << name << endl;

    get(var.x, name + "_x", def, communicate);
    get(var.y, name + "_y", def, communicate);
    get(var.z, name + "_z", def, communicate);

  } else {
    output << _("\tReading contravariant vector ") << name << endl;

    get(var.x, name + "x", def, communicate);
    get(var.y, name + "y", def, communicate);
    get(var.z, name + "z", def, communicate);
  }

  return 0;
}

int Mesh::get(Vector3D& var, const std::string& name, BoutReal def, bool communicate) {
  TRACE("Loading 3D vector: Mesh::get(Vector3D, {:s})", name);

  if (var.covariant) {
    output << _("\tReading covariant vector ") << name << endl;

    get(var.x, name + "_x", def, communicate);
    get(var.y, name + "_y", def, communicate);
    get(var.z, name + "_z", def, communicate);

  } else {
    output << ("\tReading contravariant vector ") << name << endl;

    get(var.x, name + "x", def, communicate);
    get(var.y, name + "y", def, communicate);
    get(var.z, name + "z", def, communicate);
  }

  return 0;
}

bool Mesh::isDataSourceGridFile() const { return source != nullptr and source->is_file; }

bool Mesh::isUnstructured() {
  if (!is_unstructured.has_value()) {
    if (source == nullptr) {
      return false;
    }
    int unstructured{0};
    if (sourceHasVar("unstructured")) {
      get(unstructured, "unstructured", 0);
    }
    is_unstructured = (unstructured != 0);
  }
  return *is_unstructured;
}

int Mesh::wallLayout() {
  if (!wall_layout.has_value()) {
    if (source == nullptr) {
      return 0;
    }
    if (!isUnstructured()) {
      wall_layout = 0;
      return 0;
    }
    int layout{-1};
    const bool has_layout = sourceHasVar("wall_layout");
    if (has_layout) {
      get(layout, "wall_layout", -1);
    }
    if (layout != 1) {
      throw BoutException(
          "unstructured grids must have wall_layout = 1; regenerate the grid with the "
          "current zoidberg ({:s})",
          has_layout ? fmt::format("found wall_layout = {:d}", layout)
                     : std::string("wall_layout is missing"));
    }
    wall_layout = layout;
  }
  return *wall_layout;
}

int Mesh::wallPlacement() {
  if (!wall_placement.has_value()) {
    if (source == nullptr) {
      return 0;
    }
    int placement{0};
    if (isUnstructured() and sourceHasVar("wall_placement")) {
      get(placement, "wall_placement", 0);
    }
    if (placement != 0 and placement != 1) {
      throw BoutException("unstructured grids must have wall_placement = 0 or 1 (or "
                          "none); found wall_placement = {:d}",
                          placement);
    }
    wall_placement = placement;
  }
  return *wall_placement;
}

void Mesh::checkRestartWallPlacement(const Options& restart) {
  const bool has_placement = restart.isSet("wall_placement");
  const int placement = has_placement ? restart["wall_placement"].as<int>() : 0;
  if (placement != wallPlacement()) {
    if (not has_placement) {
      throw BoutException(
          "The restart file has no wall_placement (written before BOUT++ saved it, "
          "or by a tool that does not copy it; it counts as 0), the grid "
          "wall_placement = {:d}: such a restart file fits only a grid with the walls "
          "at the x ends. If it was written with this grid, add the integer "
          "wall_placement = {:d} to the restart files",
          wallPlacement(), wallPlacement());
    }
    throw BoutException(
        "The restart file has wall_placement = {:d}, the grid wall_placement = {:d} "
        "(0 if absent): the nodes of the grid are at other x positions than in the "
        "run that wrote the restart file, so its fields do not fit the grid. Restart "
        "with the grid the restart file was written with",
        placement, wallPlacement());
  }
}

void Mesh::createWallBoundaries() {
  if (!isUnstructured()) {
    return;
  }
  wallLayout(); // Refuses grids without wall_layout = 1
  if (!sourceHasVar("wall_node")) {
    throw BoutException("The unstructured grid has no wall_node");
  }
  Field3D wall_node{this};
  get(wall_node, "wall_node", -1.0, false);

  Region<Ind3D>::RegionIndices walls;
  Region<Ind2D>::RegionIndices walls_2d;
  std::array<std::vector<std::pair<int, int>>, 2> nodes; // inner, outer
  BOUT_FOR_SERIAL(i, getRegion3D("RGN_NOBNDRY")) {
    const int kind = ROUND(wall_node[i]);
    if (kind != ROUND(wall_node(i.x(), i.y(), zstart))) {
      throw BoutException("wall_node differs between z = {:d} and {:d} at ({:d}, {:d}): "
                          "a node is a wall node at every z or at none",
                          zstart, i.z(), i.x(), i.y());
    }
    if (kind < 0 or kind > 2) {
      throw BoutException("wall_node = {:d} at ({:d}, {:d}, {:d}): expected 0, 1 or 2 "
                          "inside the x range",
                          kind, i.x(), i.y(), i.z());
    }
    if (kind == 0) {
      continue;
    }
    walls.push_back(i);
    if (i.z() == zstart) {
      walls_2d.emplace_back((i.x() * LocalNy) + i.y(), LocalNy, 1);
      nodes[kind - 1].emplace_back(i.x(), i.y());
    }
  }
  addRegion3D("RGN_WALL_NODES", Region<Ind3D>(walls));
  addRegion2D("RGN_WALL_NODES", Region<Ind2D>(walls_2d));
  addRegion3D("RGN_EVOLVING",
              mask(getRegion3D("RGN_NOBNDRY"), getRegion3D("RGN_WALL_NODES")));
  addRegion2D("RGN_EVOLVING",
              mask(getRegion2D("RGN_NOBNDRY"), getRegion2D("RGN_WALL_NODES")));

  const std::array<std::pair<const char*, BndryLoc>, 2> sides{
      {{"wall_in", BNDRY_XIN}, {"wall_out", BNDRY_XOUT}}};
  for (std::size_t side = 0; side < sides.size(); ++side) {
    if (!nodes[side].empty()) {
      output_info.write(_f("\tWall boundary region {:s}: {:d} nodes\n"),
                        sides[side].first, nodes[side].size());
      addBoundary(std::make_shared<BoundaryRegionNodes>(
          sides[side].first, sides[side].second, std::move(nodes[side]), this));
    }
  }
}

bool Mesh::sourceHasVar(const std::string& name) {
  TRACE("Mesh::sourceHasVar({:s})", name);
  if (source == nullptr) {
    return false;
  }
  return source->hasVar(name);
}

std::vector<int> Mesh::sourceVarShape(const std::string& name) {
  if (source == nullptr) {
    return {};
  }
  return source->getShape(name);
}

/// Wrapper for GridDataSource::hasXBoundaryGuards
bool Mesh::sourceHasXBoundaryGuards() { return source->hasXBoundaryGuards(this); }

/// Wrapper for GridDataSource::hasYBoundaryGuards
bool Mesh::sourceHasYBoundaryGuards() { return source->hasYBoundaryGuards(); }

/**************************************************************************
 * Communications
 **************************************************************************/

void Mesh::communicateXZ(FieldGroup& g) {

  // Send data
  comm_handle h = sendX(g);

  // Wait for data from other processors
  wait(h);
}

void Mesh::communicateYZ(FieldGroup& g) {

  // Send data
  comm_handle h = sendY(g);

  // Wait for data from other processors
  wait(h);

  // Calculate yup and ydown fields for 3D fields
  if (calcParallelSlices_on_communicate) {
    for (const auto& fptr : g.field3d()) {
      fptr->calcParallelSlices();
    }
  }
}

void Mesh::communicate(FieldGroup& g) {

  if (not exchange_y_guards) {
    // Send data in x-direction only
    comm_handle h = sendX(g);

    // Wait for data from other processors
    wait(h);
  } else if (include_corner_cells) {
    // Send data in y-direction
    comm_handle h = sendY(g);

    // Wait for data from other processors
    wait(h);

    // Send data in x-direction
    h = sendX(g);

    // Wait for data from other processors
    wait(h);
  } else {
    // Send data
    comm_handle h = send(g);

    // Wait for data from other processors
    wait(h);
  }

  // Calculate yup and ydown fields for 3D fields
  if (calcParallelSlices_on_communicate) {
    for (const auto& fptr : g.field3d()) {
      fptr->calcParallelSlices();
    }
  }
}

int Mesh::msg_len(const std::vector<Field*>& var_list, int xge, int xlt, int yge,
                  int ylt) const {
  int len = 0;

  using enum Field::FieldType;

  const auto x_length = xlt - xge;
  const auto y_length = ylt - yge;
  const auto z_length = LocalNz;

  /// Loop over variables
  for (const auto& var : var_list) {
    switch (var->field_type()) {
    case field3d:
      len += x_length * y_length * z_length * var->elementSize();
      break;
    case field2d:
      len += x_length * y_length * var->elementSize();
      break;
    case fieldperp:
      len += x_length * z_length * var->elementSize();
      break;
    }
  }

  return len;
}

bool Mesh::periodicY(int jx) const {
  BoutReal ts;
  return periodicY(jx, ts);
}

int Mesh::ySize(int jx) const {
  // Get the size of a surface in Y using MPI communicator
  MPI_Comm comm = getYcomm(jx);

  int local = yend - ystart + 1;
  int all;
  mpi->MPI_Allreduce(&local, &all, 1, MPI_INT, MPI_SUM, comm);
  return all;
}

int Mesh::localSize3D() {
  if (localNumCells3D < 0) {
    const int xs = firstX() ? xstart - 1 : xstart;
    const int xe = lastX() ? xend + 2 : xend + 1;
    const int nx = xe - xs;
    const int ny = yend - ystart + 1;
    const int nz = LocalNz;
    localNumCells3D = nx * ny * nz;
    for (RangeIterator it = iterateBndryLowerY(); !it.isDone(); it++) {
      if (it.ind == xstart) {
        localNumCells3D += nz;
      }
      if (it.ind == xend) {
        localNumCells3D += nz;
      }
      localNumCells3D += nz;
    }
    for (RangeIterator it = iterateBndryUpperY(); !it.isDone(); it++) {
      if (it.ind == xstart) {
        localNumCells3D += nz;
      }
      if (it.ind == xend) {
        localNumCells3D += nz;
      }
      localNumCells3D += nz;
    }
  }
  return localNumCells3D;
}

int Mesh::localSize2D() {
  if (localNumCells2D < 0) {
    const int xs = firstX() ? xstart - 1 : xstart;
    const int xe = lastX() ? xend + 2 : xend + 1;
    const int nx = xe - xs;
    const int ny = yend - ystart + 1;
    localNumCells2D = nx * ny;
    for (RangeIterator it = iterateBndryLowerY(); !it.isDone(); it++) {
      if (it.ind == xstart) {
        localNumCells2D += 1;
      }
      if (it.ind == xend) {
        localNumCells2D += 1;
      }
      localNumCells2D += 1;
    }
    for (RangeIterator it = iterateBndryUpperY(); !it.isDone(); it++) {
      if (it.ind == xstart) {
        localNumCells2D += 1;
      }
      if (it.ind == xend) {
        localNumCells2D += 1;
      }
      localNumCells2D += 1;
    }
  }
  return localNumCells2D;
}

int Mesh::localSizePerp() {
  if (localNumCellsPerp < 0) {
    const int xs = firstX() ? xstart - 1 : xstart;
    const int xe = lastX() ? xend + 2 : xend + 1;
    const int nx = xe - xs;
    const int nz = LocalNz;
    localNumCellsPerp = nx * nz;
  }
  return localNumCellsPerp;
}

int Mesh::globalStartIndex3D() {
  int localSize = localSize3D();
  int cumulativeSize = 0;
  mpi->MPI_Scan(&localSize, &cumulativeSize, 1, MPI_INT, MPI_SUM, BoutComm::get());
  return cumulativeSize - localSize;
}

int Mesh::globalStartIndex2D() {
  int localSize = localSize2D();
  int cumulativeSize = 0;
  mpi->MPI_Scan(&localSize, &cumulativeSize, 1, MPI_INT, MPI_SUM, BoutComm::get());
  return cumulativeSize - localSize;
}

int Mesh::globalStartIndexPerp() {
  int localSize = localSizePerp();
  int cumulativeSize = 0;
  mpi->MPI_Scan(&localSize, &cumulativeSize, 1, MPI_INT, MPI_SUM, getXZcomm());
  return cumulativeSize - localSize;
}

const std::vector<int> Mesh::readInts(const std::string& name, int n) {
  TRACE("Mesh::readInts({:s})", name);

  if (source == nullptr) {
    throw BoutException("Can't read integer array {:s} as 'Mesh::source' is nullptr\n",
                        name);
  }

  std::vector<int> result;

  if (source->hasVar(name)) {
    if (!source->get(this, result, name, n, 0)) {
      // Error reading
      throw BoutException(_f("Could not read integer array '{:s}'\n"), name.c_str());
    }
  } else {
    // Not found
    throw BoutException(_f("Missing integer array {:s}\n"), name.c_str());
  }

  return result;
}

std::shared_ptr<Coordinates>
Mesh::createDefaultCoordinates(const CELL_LOC location,
                               bool force_interpolate_from_centre) {

  if (location == CELL_CENTRE || location == CELL_DEFAULT) {
    // Initialize coordinates from input
    return std::make_shared<Coordinates>(this, options);
  }
  // Interpolate coordinates from CELL_CENTRE version
  return std::make_shared<Coordinates>(this, options, location,
                                       getCoordinates(CELL_CENTRE),
                                       force_interpolate_from_centre);
}

std::shared_ptr<Coordinates> Mesh::getCoordinatesSmart(CELL_LOC location) {
  ASSERT1(location != CELL_DEFAULT);
  ASSERT1(location != CELL_VSHIFT);

  auto found = coords_map.find(location);
  if (found != coords_map.end()) {
    // True branch most common, returns immediately
    return found->second;
  }

  // No coordinate system set. Create default
  // Note that this can't be allocated here due to incomplete type
  // (circular dependency between Mesh and Coordinates)
  auto inserted = coords_map.emplace(location, nullptr);
  auto force_interpolate_from_centre = false;
  inserted.first->second =
      createDefaultCoordinates(location, force_interpolate_from_centre);

  auto recalculate_staggered = false;
  inserted.first->second->recalculateAndReset(recalculate_staggered,
                                              force_interpolate_from_centre);

  inserted.first->second->communicateMetricTensor();
  inserted.first->second->communicateDz();

  return inserted.first->second;
}

const Region<>& Mesh::getRegion3D(const std::string& region_name) const {
  const auto found = regionMap3D.find(region_name);
  if (found == end(regionMap3D)) {
    throw BoutException(_f("Couldn't find region {:s} in regionMap3D"), region_name);
  }
  return region3D[found->second];
}

size_t Mesh::getRegionID(const std::string& region_name) const {
  const auto found = regionMap3D.find(region_name);
  if (found == end(regionMap3D)) {
    throw BoutException(_f("Couldn't find region {:s} in regionMap3D"), region_name);
  }
  return found->second;
}

const Region<Ind2D>& Mesh::getRegion2D(const std::string& region_name) const {
  const auto found = regionMap2D.find(region_name);
  if (found == end(regionMap2D)) {
    throw BoutException(_f("Couldn't find region {:s} in regionMap2D"), region_name);
  }
  return found->second;
}

const Region<IndPerp>& Mesh::getRegionPerp(const std::string& region_name) const {
  const auto found = regionMapPerp.find(region_name);
  if (found == end(regionMapPerp)) {
    throw BoutException(_f("Couldn't find region {:s} in regionMapPerp"), region_name);
  }
  return found->second;
}

bool Mesh::hasRegion3D(const std::string& region_name) const {
  return regionMap3D.find(region_name) != std::end(regionMap3D);
}

bool Mesh::hasRegion2D(const std::string& region_name) const {
  return regionMap2D.find(region_name) != std::end(regionMap2D);
}

bool Mesh::hasRegionPerp(const std::string& region_name) const {
  return regionMapPerp.find(region_name) != std::end(regionMapPerp);
}

void Mesh::addRegion3D(const std::string& region_name, const Region<>& region) {
  if (regionMap3D.count(region_name)) {
    throw BoutException(
        _f("Trying to add an already existing region {:s} to regionMap3D"), region_name);
  }

  std::optional<size_t> id;
  for (size_t i = 0; i < region3D.size(); ++i) {
    if (region3D[i] == region) {
      id = i;
      break;
    }
  }
  if (!id.has_value()) {
    id = region3D.size();
    region3D.push_back(region);
  }

  regionMap3D[region_name] = id.value();

  output_verbose.write(_f("Registered region 3D {:s}"), region_name);
  output_verbose << "\n:\t" << region.getStats() << "\n";
}

void Mesh::addRegion2D(const std::string& region_name, const Region<Ind2D>& region) {
  if (regionMap2D.count(region_name)) {
    throw BoutException(
        _f("Trying to add an already existing region {:s} to regionMap2D"), region_name);
  }
  regionMap2D[region_name] = region;
  output_verbose.write(_f("Registered region 2D {:s}"), region_name);
  output_verbose << "\n:\t" << region.getStats() << "\n";
}

void Mesh::addRegionPerp(const std::string& region_name, const Region<IndPerp>& region) {
  if (regionMapPerp.count(region_name)) {
    throw BoutException(
        _f("Trying to add an already existing region {:s} to regionMapPerp"),
        region_name);
  }
  regionMapPerp[region_name] = region;
  output_verbose.write(_f("Registered region Perp {:s}"), region_name);
  output_verbose << "\n:\t" << region.getStats() << "\n";
}

void Mesh::createDefaultRegions() {
  //3D regions
  addRegion3D("RGN_ALL", Region<Ind3D>(0, LocalNx - 1, 0, LocalNy - 1, 0, LocalNz - 1,
                                       LocalNy, LocalNz, maxregionblocksize));
  addRegion3D("RGN_NOBNDRY", Region<Ind3D>(xstart, xend, ystart, yend, zstart, zend,
                                           LocalNy, LocalNz, maxregionblocksize));
  addRegion3D("RGN_NOX", Region<Ind3D>(xstart, xend, 0, LocalNy - 1, 0, LocalNz - 1,
                                       LocalNy, LocalNz, maxregionblocksize));
  addRegion3D("RGN_NOY", Region<Ind3D>(0, LocalNx - 1, ystart, yend, 0, LocalNz - 1,
                                       LocalNy, LocalNz, maxregionblocksize));
  addRegion3D("RGN_NOZ", Region<Ind3D>(0, LocalNx - 1, 0, LocalNy - 1, zstart, zend,
                                       LocalNy, LocalNz, maxregionblocksize));
  addRegion3D("RGN_GUARDS", mask(getRegion3D("RGN_ALL"), getRegion3D("RGN_NOBNDRY")));
  addRegion3D("RGN_XGUARDS_IN", Region<Ind3D>(0, xstart - 1, ystart, yend, zstart, zend,
                                              LocalNy, LocalNz, maxregionblocksize));
  addRegion3D("RGN_XGUARDS_OUT",
              Region<Ind3D>(xend + 1, LocalNx - 1, ystart, yend, zstart, zend, LocalNy,
                            LocalNz, maxregionblocksize));
  addRegion3D("RGN_XGUARDS",
              getRegion3D("RGN_XGUARDS_IN") + getRegion3D("RGN_XGUARDS_OUT"));
  addRegion3D("RGN_YGUARDS_IN", Region<Ind3D>(xstart, xend, 0, ystart - 1, zstart, zend,
                                              LocalNy, LocalNz, maxregionblocksize));
  addRegion3D("RGN_YGUARDS_OUT",
              Region<Ind3D>(xstart, xend, yend + 1, LocalNy - 1, zstart, zend, LocalNy,
                            LocalNz, maxregionblocksize));
  addRegion3D("RGN_YGUARDS",
              getRegion3D("RGN_YGUARDS_IN") + getRegion3D("RGN_YGUARDS_OUT"));
  addRegion3D("RGN_ZGUARDS_IN", Region<Ind3D>(xstart, xend, ystart, yend, 0, zstart - 1,
                                              LocalNy, LocalNz, maxregionblocksize));
  addRegion3D("RGN_ZGUARDS_OUT",
              Region<Ind3D>(xstart, xend, ystart, yend, zend + 1, LocalNz - 1, LocalNy,
                            LocalNz, maxregionblocksize));
  addRegion3D("RGN_ZGUARDS",
              getRegion3D("RGN_ZGUARDS_IN") + getRegion3D("RGN_ZGUARDS_OUT"));
  addRegion3D("RGN_NOCORNERS", (getRegion3D("RGN_NOBNDRY") + getRegion3D("RGN_XGUARDS")
                                + getRegion3D("RGN_YGUARDS") + getRegion3D("RGN_ZGUARDS"))
                                   .unique());

  for (int offset_ = -ystart; offset_ <= ystart; ++offset_) {
    const auto region = fmt::format("RGN_YPAR_{:+d}", offset_);
    addRegion3D(region, Region<Ind3D>(xstart, xend, ystart + offset_, yend + offset_, 0,
                                      LocalNz - 1, LocalNy, LocalNz));
  }

  //2D regions
  addRegion2D("RGN_ALL", Region<Ind2D>(0, LocalNx - 1, 0, LocalNy - 1, 0, 0, LocalNy, 1,
                                       maxregionblocksize));
  addRegion2D("RGN_NOBNDRY", Region<Ind2D>(xstart, xend, ystart, yend, 0, 0, LocalNy, 1,
                                           maxregionblocksize));
  addRegion2D("RGN_NOX", Region<Ind2D>(xstart, xend, 0, LocalNy - 1, 0, 0, LocalNy, 1,
                                       maxregionblocksize));
  addRegion2D("RGN_NOY", Region<Ind2D>(0, LocalNx - 1, ystart, yend, 0, 0, LocalNy, 1,
                                       maxregionblocksize));
  addRegion2D("RGN_NOZ", Region<Ind2D>(0, LocalNx - 1, 0, LocalNy - 1, 0, 0, LocalNy, 1,
                                       maxregionblocksize));
  addRegion2D("RGN_GUARDS", mask(getRegion2D("RGN_ALL"), getRegion2D("RGN_NOBNDRY")));
  addRegion2D("RGN_XGUARDS", Region<Ind2D>(0, xstart - 1, ystart, yend, 0, 0, LocalNy, 1,
                                           maxregionblocksize)
                                 + Region<Ind2D>(xend + 1, LocalNx - 1, ystart, yend, 0,
                                                 0, LocalNy, 1, maxregionblocksize));
  addRegion2D("RGN_YGUARDS", Region<Ind2D>(xstart, xend, 0, ystart - 1, 0, 0, LocalNy, 1,
                                           maxregionblocksize)
                                 + Region<Ind2D>(xstart, xend, yend + 1, LocalNy - 1, 0,
                                                 0, LocalNy, 1, maxregionblocksize));
  addRegion2D("RGN_ZGUARDS", Region<Ind2D>(xstart, xend, ystart, yend, 0, -1, LocalNy, 1,
                                           maxregionblocksize)
                                 + Region<Ind2D>(xstart, xend, ystart, yend, 0, -1,
                                                 LocalNy, 1, maxregionblocksize));
  addRegion2D("RGN_NOCORNERS", (getRegion2D("RGN_NOBNDRY") + getRegion2D("RGN_XGUARDS")
                                + getRegion2D("RGN_YGUARDS") + getRegion2D("RGN_ZGUARDS"))
                                   .unique());

  // Perp regions
  addRegionPerp("RGN_ALL", Region<IndPerp>(0, LocalNx - 1, 0, 0, 0, LocalNz - 1, 1,
                                           LocalNz, maxregionblocksize));
  addRegionPerp("RGN_NOBNDRY", Region<IndPerp>(xstart, xend, 0, 0, zstart, zend, 1,
                                               LocalNz, maxregionblocksize));
  addRegionPerp("RGN_NOX", Region<IndPerp>(xstart, xend, 0, 0, 0, LocalNz - 1, 1, LocalNz,
                                           maxregionblocksize)); // Same as NOBNDRY
  addRegionPerp("RGN_NOY", Region<IndPerp>(0, LocalNx - 1, 0, 0, 0, LocalNz - 1, 1,
                                           LocalNz, maxregionblocksize));

  addRegionPerp("RGN_NOZ", Region<IndPerp>(0, LocalNx - 1, 0, 0, zstart, zend, 1, LocalNz,
                                           maxregionblocksize));
  addRegionPerp("RGN_GUARDS",
                mask(getRegionPerp("RGN_ALL"), getRegionPerp("RGN_NOBNDRY")));
  addRegionPerp(
      "RGN_XGUARDS",
      Region<IndPerp>(0, xstart - 1, 0, 0, zstart, zend, 1, LocalNz, maxregionblocksize)
          + Region<IndPerp>(xend + 1, LocalNx - 1, 0, 0, zstart, zend, 1, LocalNz,
                            maxregionblocksize));
  addRegionPerp("RGN_YGUARDS", Region<IndPerp>(xstart, xend, 0, -1, zstart, zend, 1,
                                               LocalNz, maxregionblocksize)
                                   + Region<IndPerp>(xstart, xend, 0, -1, zstart, zend, 1,
                                                     LocalNz, maxregionblocksize));
  addRegionPerp(
      "RGN_ZGUARDS",
      Region<IndPerp>(xstart, xend, 0, 0, 0, zstart - 1, 1, LocalNz, maxregionblocksize)
          + Region<IndPerp>(xstart, xend, 0, 0, zend + 1, LocalNz - 1, 1, LocalNz,
                            maxregionblocksize));
  addRegionPerp("RGN_NOCORNERS",
                (getRegionPerp("RGN_NOBNDRY") + getRegionPerp("RGN_XGUARDS")
                 + getRegionPerp("RGN_YGUARDS") + getRegionPerp("RGN_ZGUARDS"))
                    .unique());

  // Construct index lookup for 3D-->2D
  indexLookup3Dto2D = Array<int>(LocalNx * LocalNy * LocalNz);
  BOUT_FOR(ind3D, getRegion3D("RGN_ALL")) {
    indexLookup3Dto2D[ind3D.ind] = ind3Dto2D(ind3D).ind;
  }
}

void Mesh::recalculateStaggeredCoordinates() {
  for (auto& i : coords_map) {
    CELL_LOC location = i.first;

    if (location == CELL_CENTRE) {
      // Only reset staggered locations
      continue;
    }

    auto force_interpolate_from_centre = true;
    Coordinates& new_coordinates =
        *createDefaultCoordinates(location, force_interpolate_from_centre);

    auto recalculate_staggered = false;
    new_coordinates.recalculateAndReset(recalculate_staggered,
                                        force_interpolate_from_centre);
    *coords_map[location] = std::move(new_coordinates);
  }
}

std::optional<size_t> Mesh::getCommonRegion(std::optional<size_t> lhs,
                                            std::optional<size_t> rhs) {
  if (!lhs.has_value()) {
    return rhs;
  }
  if (!rhs.has_value()) {
    return lhs;
  }
  if (lhs.value() == rhs.value()) {
    return lhs;
  }
  const size_t low = std::min(lhs.value(), rhs.value());
  const size_t high = std::max(lhs.value(), rhs.value());

  /* This function finds the ID of the region corresponding to the
     intersection of two regions, and caches the result. The cache is a
     vector, indexed by some function of the two input IDs. Because the
     intersection of two regions doesn't depend on the order, and the
     intersection of a region with itself is the identity operation, we can
     order the IDs numerically and use a generalised triangle number:
     $[n (n - 1) / 2] + m$ to construct the cache index. This diagram shows
     the result for the first few numbers:
       |  0  1  2  3
     ----------------
     0 |
     1 |  0
     2 |  1  2
     3 |  3  4  5
     4 |  6  7  8  9

     These indices might be sparse, but presumably we don't expect to store
     very many intersections so this shouldn't give much overhead.

     After calculating the cache index, we look it up in the cache (possibly
     reallocating to ensure it's large enough). If the index is in the cache,
     we can just return it as-is, otherwise we need to do a bit more work.

     First, we need to fully compute the intersection of the two regions. We
     then check if this corresponds to an existing region. If so, we cache the
     ID of that region and return it. Otherwise, we need to store this new
     region in `region3D` -- the index in this vector is the ID we need to
     cache and return here.
   */
  const size_t pos = (high * (high - 1)) / 2 + low;
  if (region3Dintersect.size() <= pos) {
    BOUT_OMP_SAFE(critical(mesh_intersection_realloc))
    // By default this function does not need the mutex, however, if we are
    // going to allocate global memory, we need to use a mutex.
    // Now that we have the mutex, we need to check again whether a
    // different thread was faster and already allocated.
    // BOUT_OMP_SAFE(single) would work in most cases, but it would fail if the
    // function is called in parallel with different arguments. While BOUT++
    // is not currently doing it, other openmp parallised projects might be
    // calling BOUT++ in this way.
#if BOUT_USE_OPENMP
    if (region3Dintersect.size() <= pos)
#endif
    {
      region3Dintersect.resize(pos + 1, std::nullopt);
    }
  }
  if (region3Dintersect[pos].has_value()) {
    return region3Dintersect[pos];
  }
  {
    BOUT_OMP_SAFE(critical(mesh_intersection))
    // See comment above why we need to check again in case of OpenMP
#if BOUT_USE_OPENMP
    if (!region3Dintersect[pos].has_value())
#endif
    {
      auto common = intersection(region3D[low], region3D[high]);
      for (size_t i = 0; i < region3D.size(); ++i) {
        if (common == region3D[i]) {
          region3Dintersect[pos] = i;
          break;
        }
      }
      if (!region3Dintersect[pos].has_value()) {
        region3Dintersect[pos] = region3D.size();
        region3D.push_back(common);
      }
    }
  }
  return region3Dintersect[pos];
}

namespace bout::detail {
std::optional<size_t> meshGetCommonRegionID(Mesh* mesh, std::optional<size_t> regionID1,
                                            std::optional<size_t> regionID2) {
  return mesh->getCommonRegion(regionID1, regionID2);
}
} // namespace bout::detail
