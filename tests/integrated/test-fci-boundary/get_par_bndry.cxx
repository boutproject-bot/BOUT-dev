#include "bout/bout.hxx"
#include "bout/field3d.hxx"
#include "bout/field_factory.hxx"
#include "bout/globals.hxx"
#include "bout/options.hxx"
#include "bout/options_io.hxx"
#include "bout/output.hxx"
#include "bout/yboundary_regions.hxx"

#include <fmt/format.h>

#include <cstdlib>

#include <vector>

int main(int argc, char** argv) {
  BoutInitialise(argc, argv);

  using bout::globals::mesh;

  std::vector<Field3D> fields(static_cast<int>(BoundaryParType::SIZE), Field3D{0.0});

  Options dump;
  for (int i = 0; i < fields.size(); i++) {
    fields[i].allocate();
    const auto boundary = static_cast<BoundaryParType>(i);
    const auto boundary_name = toString(boundary);
    mesh->communicate(fields[i]);
    // Number of valid points next to each boundary point (-1: no point)
    Field3D valid{-1.0};
    valid.allocate();
    for (auto& bndry_par : mesh->getBoundariesPar(boundary)) {
      output.write("{:s} region\n", boundary_name);
      for (const auto& pnt : *bndry_par) {
        fields[i][pnt.ind()] += 1;
        valid[pnt.ind()] = pnt.valid();
        output.write("{:s} increment\n", boundary_name);
      }
    }
    output.write("{:s} done\n", boundary_name);

    dump[fmt::format("field_{:s}", boundary_name)] = fields[i];
    dump[fmt::format("valid_{:s}", boundary_name)] = valid;
  }
  for (const auto& name : {"forward_xt_prime", "backward_xt_prime"}) {
    Field3D tmp;
    mesh->get(tmp, name);
    dump[name] = tmp;
  }

  {
    const auto& ybndry = mesh->getCoordinates()->getYBoundary();

    std::vector<Field3D> fields((mesh->ystart * 2) + 1, Field3D{0.0});
    for (auto& field : fields) {
      field.allocate();
    }
    ybndry.iter(
        [&](const auto& pnt) { fields[pnt.dir() + mesh->ystart][pnt.ind()] += 1; });

    for (int i = -mesh->ystart; i <= mesh->ystart; ++i) {
      dump[fmt::format("ybndry_{}", i)] = fields[i + mesh->ystart];
    }

    // Which cells the boundary says it contains in each direction, and how
    // many steps along the field the boundary is from each cell (0: none)
    Field3D contains_upper{0.0};
    Field3D contains_lower{0.0};
    Field3D steps_upper{0.0};
    Field3D steps_lower{0.0};
    for (auto* field : {&contains_upper, &contains_lower, &steps_upper, &steps_lower}) {
      field->allocate();
    }
    BOUT_FOR(i, contains_upper.getRegion("RGN_NOBNDRY")) {
      contains_upper[i] = ybndry.contains<+1>(i) ? 1.0 : 0.0;
      contains_lower[i] = ybndry.contains<-1>(i) ? 1.0 : 0.0;
    }
    ybndry.iter([&](const auto& pnt) {
      (pnt.dir() > 0 ? steps_upper : steps_lower)[pnt.ind()] = std::abs(pnt.offset());
    });
    dump["contains_upper"] = contains_upper;
    dump["contains_lower"] = contains_lower;
    dump["steps_upper"] = steps_upper;
    dump["steps_lower"] = steps_lower;
  }

  bout::writeDefaultOutputFile(dump);

  BoutFinalise();
}
