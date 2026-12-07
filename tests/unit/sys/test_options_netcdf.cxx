// Test reading and writing to NetCDF

#include "bout/build_defines.hxx"
#include "bout/utils.hxx"

#if BOUT_HAS_NETCDF && !BOUT_HAS_LEGACY_NETCDF

#include "gtest/gtest.h"

#include "test_extras.hxx"
#include "test_tmpfiles.hxx"
#include "bout/field3d.hxx"
#include "bout/griddata.hxx"
#include "bout/mesh.hxx"
#include "bout/options_io.hxx"

using bout::OptionsIO;

#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "fake_mesh_fixture.hxx"

// Reuse the "standard" fixture for FakeMesh
class OptionsNetCDFTest : public FakeMeshFixture {
public:
  // A temporary filename
  bout::testing::TempFile filename;
  WithQuietOutput quiet{output_info};
};

TEST_F(OptionsNetCDFTest, ReadWriteInt) {
  {
    Options options;
    options["test"] = 42;

    // Write the file
    OptionsIO::create(filename)->write(options);
  }

  // Read again
  Options data = OptionsIO::create(filename)->read();

  EXPECT_EQ(data["test"], 42);
}

TEST_F(OptionsNetCDFTest, ReadWriteString) {
  {
    Options options;
    options["test"] = std::string{"hello"};

    // Write file
    OptionsIO::create(filename)->write(options);
  }

  // Read file
  Options data = OptionsIO::create(filename)->read();

  EXPECT_EQ(data["test"], std::string("hello"));
}

TEST_F(OptionsNetCDFTest, ReadWriteField2D) {
  {
    Options options;
    options["test"] = Field2D(1.0);

    // Write file
    OptionsIO::create(filename)->write(options);
  }

  // Read file
  Options data = OptionsIO::create(filename)->read();

  Field2D value = data["test"].as<Field2D>(bout::globals::mesh);

  EXPECT_DOUBLE_EQ(value(0, 1), 1.0);
  EXPECT_DOUBLE_EQ(value(1, 0), 1.0);
}

TEST_F(OptionsNetCDFTest, ReadWriteField3D) {
  {
    Options options;
    options["test"] = Field3D(2.4);

    // Write file
    OptionsIO::create(filename)->write(options);
  }

  // Read file
  Options data = OptionsIO::create(filename)->read();

  Field3D value = data["test"].as<Field3D>(bout::globals::mesh);

  EXPECT_DOUBLE_EQ(value(0, 1, 0), 2.4);
  EXPECT_DOUBLE_EQ(value(1, 0, 1), 2.4);
  EXPECT_DOUBLE_EQ(value(1, 1, 1), 2.4);
}

TEST_F(OptionsNetCDFTest, ReadWriteMatrixInt) {
  constexpr int nx = 2;
  constexpr int ny = 3;
  Matrix<int> matrix_in(nx, ny);
  int count = 0;

  for (int i = 0; i < nx; ++i) {
    for (int j = 0; j < ny; ++j) {
      matrix_in(i, j) = ++count;
    }
  }

  {
    Options options{{"int_matrix", matrix_in}};
    OptionsIO::create(filename)->write(options);
  }

  Options data = OptionsIO::create(filename)->read();

  const auto matrix_out = data["int_matrix"].as<Matrix<int>>();
  ASSERT_EQ(matrix_out(nx - 1, ny - 1), matrix_in(nx - 1, ny - 1));
}

TEST_F(OptionsNetCDFTest, Groups) {
  {
    Options options;
    options["test"]["key"] = 42;

    // Write file
    OptionsIO::create(filename)->write(options);
  }

  // Read file
  Options data = OptionsIO::create(filename)->read();
  EXPECT_EQ(data["test"]["key"], 42);
}

TEST_F(OptionsNetCDFTest, AttributeInt) {
  {
    Options options;
    options["test"] = 3;
    options["test"].attributes["thing"] = 4;

    // Write file
    OptionsIO::create(filename)->write(options);
  }

  // Read file
  Options data = OptionsIO::create(filename)->read();
  EXPECT_EQ(data["test"].attributes["thing"].as<int>(), 4);
}

TEST_F(OptionsNetCDFTest, AttributeBoutReal) {
  {
    Options options;
    options["test"] = 3;
    options["test"].attributes["thing"] = 3.14;

    // Write file
    OptionsIO::create(filename)->write(options);
  }

  // Read file
  Options data = OptionsIO::create(filename)->read();
  EXPECT_DOUBLE_EQ(data["test"].attributes["thing"].as<BoutReal>(), 3.14);
}

TEST_F(OptionsNetCDFTest, AttributeString) {
  {
    Options options;
    options["test"] = 3;
    options["test"].attributes["thing"] = "hello";

    // Write file
    OptionsIO::create(filename)->write(options);
  }

  // Read file
  Options data = OptionsIO::create(filename)->read();
  EXPECT_EQ(data["test"].attributes["thing"].as<std::string>(), "hello");
}

TEST_F(OptionsNetCDFTest, Field2DWriteCellCentre) {
  {
    Options options;
    options["f2d"] = Field2D(2.0);

    // Write file
    OptionsIO::create(filename)->write(options);
  }

  // Read file
  Options data = OptionsIO::create(filename)->read();

  EXPECT_EQ(data["f2d"].attributes["cell_location"].as<std::string>(),
            toString(CELL_CENTRE));
}

TEST_F(OptionsNetCDFTest, Field2DWriteCellYLow) {
  {
    Options options;
    options["f2d"] = Field2D(2.0, mesh_staggered).setLocation(CELL_YLOW);

    // Write file
    OptionsIO::create(filename)->write(options);
  }

  // Read file
  Options data = OptionsIO::create(filename)->read();

  EXPECT_EQ(data["f2d"].attributes["cell_location"].as<std::string>(),
            toString(CELL_YLOW));
}

TEST_F(OptionsNetCDFTest, Field3DWriteCellCentre) {
  {
    Options options;
    options["f3d"] = Field3D(2.0);

    // Write file
    OptionsIO::create(filename)->write(options);
  }

  // Read file
  Options data = OptionsIO::create(filename)->read();

  EXPECT_EQ(data["f3d"].attributes["cell_location"].as<std::string>(),
            toString(CELL_CENTRE));
}

TEST_F(OptionsNetCDFTest, Field3DWriteCellYLow) {
  {
    Options options;
    options["f3d"] = Field3D(2.0, mesh_staggered).setLocation(CELL_YLOW);

    // Write file
    OptionsIO::create(filename)->write(options);
  }

  // Read file
  Options data = OptionsIO::create(filename)->read();

  EXPECT_EQ(data["f3d"].attributes["cell_location"].as<std::string>(),
            toString(CELL_YLOW));
}

TEST_F(OptionsNetCDFTest, FieldPerpWriteCellCentre) {
  {
    Options options;
    FieldPerp fperp(3.0);
    fperp.setIndex(2);
    options["fperp"] = fperp;

    // Ensure MPI is initialised, otherwise we end up creating threads while
    // the file is open, and the lock is not removed on closing.
    fperp.getMesh()->getXcomm();

    // Write file
    OptionsIO::create(filename)->write(options);
  }

  // Read file
  Options data = OptionsIO::create(filename)->read();

  EXPECT_EQ(data["fperp"].attributes["cell_location"].as<std::string>(),
            toString(CELL_CENTRE));
  EXPECT_EQ(data["fperp"].attributes["yindex_global"].as<int>(), 2);
}

TEST_F(OptionsNetCDFTest, VerifyTimesteps) {
  {
    Options options;
    options["thing1"] = 1.0;
    options["thing1"].attributes["time_dimension"] = "t";

    OptionsIO::create(filename)->write(options);
  }

  EXPECT_NO_THROW(OptionsIO::create(filename)->verifyTimesteps());

  {
    Options options;
    options["thing1"] = 2.0;
    options["thing1"].attributes["time_dimension"] = "t";

    options["thing2"] = 3.0;
    options["thing2"].attributes["time_dimension"] = "t";

    OptionsIO::create({{"type", "netcdf"}, {"file", filename.string()}, {"append", true}})
        ->write(options);
  }

  EXPECT_THROW(OptionsIO::create(filename)->verifyTimesteps(), BoutException);
}

TEST_F(OptionsNetCDFTest, WriteTimeDimension) {
  {
    Options options;
    options["thing1"].assignRepeat(1.0);       // default time dim
    options["thing2"].assignRepeat(2.0, "t2"); // non-default

    // Only write non-default time dim
    OptionsIO::create(filename)->write(options, "t2");
  }

  Options data = OptionsIO::create(filename)->read();

  EXPECT_FALSE(data.isSet("thing1"));
  EXPECT_TRUE(data.isSet("thing2"));
}

TEST_F(OptionsNetCDFTest, WriteMultipleTimeDimensions) {
  {
    Options options;
    options["thing1_t1"].assignRepeat(1.0); // default time dim
    options["thing2_t1"].assignRepeat(1.0); // default time dim

    options["thing3_t2"].assignRepeat(2.0, "t2"); // non-default
    options["thing4_t2"].assignRepeat(2.0, "t2"); // non-default

    // Write the non-default time dim twice
    OptionsIO::create(filename)->write(options, "t2");
    OptionsIO::create(filename)->write(options, "t2");
    OptionsIO::create(filename)->write(options, "t");
  }

  EXPECT_NO_THROW(OptionsIO::create(filename)->verifyTimesteps());
}

// Lazy reading: OptionsIO::read() (lazy = true) reads 1D numeric arrays
// and 3D variables only when they are used

namespace {
Array<int> testArrayInt() { return Array<int>::fromValues({3, 1, 4, 1, 5, 9}); }
// All arrays and tensors written to one file share the netCDF dimensions
// dim_0, dim_1, dim_2, so their sizes must match
Array<BoutReal> testArrayReal() {
  return Array<BoutReal>::fromValues({2.5, -1.0, 7.25, 0.0, 3.5, -8.0});
}

Tensor<int> testTensorInt() {
  Tensor<int> tensor(6, 3, 4);
  int count = 0;
  for (auto& value : tensor) {
    value = count++;
  }
  return tensor;
}

Tensor<BoutReal> testTensorReal() {
  Tensor<BoutReal> tensor(6, 3, 4);
  BoutReal count = 0.5;
  for (auto& value : tensor) {
    value = count;
    count += 1.0;
  }
  return tensor;
}

template <typename Container>
auto toVector(const Container& container) {
  return std::vector<typename Container::data_type>(std::begin(container),
                                                    std::end(container));
}
} // namespace

TEST_F(OptionsNetCDFTest, LazyReadArrayInt) {
  {
    Options options{{"array", testArrayInt()}};
    OptionsIO::create(filename)->write(options);
  }

  Options data = OptionsIO::create(filename)->read();

  EXPECT_TRUE(data.isSet("array"));
  EXPECT_FALSE(data["array"].is_loaded());
  EXPECT_EQ(data["array"].getShape(), std::vector<int>{6});
  EXPECT_EQ(toVector(data["array"].as<Array<int>>()), toVector(testArrayInt()));
  // Still not loaded: every use reads from the file
  EXPECT_FALSE(data["array"].is_loaded());
}

TEST_F(OptionsNetCDFTest, LazyReadArrayBoutReal) {
  {
    Options options{{"array", testArrayReal()}};
    OptionsIO::create(filename)->write(options);
  }

  Options data = OptionsIO::create(filename)->read();

  EXPECT_FALSE(data["array"].is_loaded());
  EXPECT_EQ(data["array"].getShape(), std::vector<int>{6});
  EXPECT_EQ(toVector(data["array"].as<Array<BoutReal>>()), toVector(testArrayReal()));
}

TEST_F(OptionsNetCDFTest, EagerReadArray) {
  {
    Options options{{"array", testArrayInt()}};
    OptionsIO::create(filename)->write(options);
  }

  Options data = OptionsIO::create(filename)->read(false);

  EXPECT_TRUE(data["array"].is_loaded());
  EXPECT_EQ(toVector(data["array"].as<Array<int>>()), toVector(testArrayInt()));
}

TEST_F(OptionsNetCDFTest, LazyReadRange) {
  {
    Options options{{"array", testArrayInt()}, {"array_real", testArrayReal()}};
    OptionsIO::create(filename)->write(options);
  }

  for (const bool lazy : {true, false}) {
    Options data = OptionsIO::create(filename)->read(lazy);
    EXPECT_EQ(data["array"].is_loaded(), not lazy);

    EXPECT_EQ(data["array"].getRange<int>(1, 3), (std::vector<int>{1, 4, 1}));
    EXPECT_EQ(data["array"].getRange<int>(0, 6), toVector(testArrayInt()));
    EXPECT_EQ(data["array"].getRange<int>(5, 1), std::vector<int>{9});
    EXPECT_TRUE(data["array"].getRange<int>(6, 0).empty());
    EXPECT_EQ(data["array"].getRange<BoutReal>(2, 2), (std::vector<BoutReal>{4.0, 1.0}));
    EXPECT_EQ(data["array_real"].getRange<BoutReal>(1, 2),
              (std::vector<BoutReal>{-1.0, 7.25}));

    EXPECT_THROW(data["array"].getRange<int>(4, 3), BoutException);
    EXPECT_THROW(data["array"].getRange<int>(-1, 2), BoutException);
    EXPECT_THROW(data["array"].getRange<int>(0, -1), BoutException);
    // start + count would overflow
    EXPECT_THROW(data["array"].getRange<int>(2, std::numeric_limits<int>::max()),
                 BoutException);
    // Reading a range does not load the array
    EXPECT_EQ(data["array"].is_loaded(), not lazy);
  }
}

TEST_F(OptionsNetCDFTest, GetRangeNotArray) {
  Options options{{"int", 3}, {"tensor", testTensorInt()}};
  EXPECT_THROW(options["int"].getRange<int>(0, 1), BoutException);
  EXPECT_THROW(options["tensor"].getRange<int>(0, 1), BoutException);
}

TEST_F(OptionsNetCDFTest, LazyReadTensorInt) {
  {
    Options options{{"tensor", testTensorInt()}};
    OptionsIO::create(filename)->write(options);
  }

  Options data = OptionsIO::create(filename)->read();

  EXPECT_FALSE(data["tensor"].is_loaded());
  EXPECT_EQ(data["tensor"].getShape(), (std::vector<int>{6, 3, 4}));
  EXPECT_EQ(toVector(data["tensor"].as<Tensor<int>>()), toVector(testTensorInt()));

  // Chunk (x = 1, y = 1..2, z = 2..3)
  const auto expected = testTensorInt();
  const auto chunk = data["tensor"].doLazyLoad(1, 1, 1, 2, 2, 3);
  EXPECT_EQ(chunk.shape(), std::make_tuple(1, 2, 2));
  for (int y = 0; y < 2; ++y) {
    for (int z = 0; z < 2; ++z) {
      EXPECT_EQ(chunk(0, y, z), expected(1, y + 1, z + 2));
    }
  }
}

TEST_F(OptionsNetCDFTest, LazyReadAsTensor) {
  {
    Options options{{"tensor", testTensorReal()}};
    OptionsIO::create(filename)->write(options);
  }

  Options data = OptionsIO::create(filename)->read();

  ASSERT_FALSE(data["tensor"].is_loaded());
  const auto tensor = data["tensor"].as<Tensor<BoutReal>>();
  EXPECT_EQ(tensor.shape(), std::make_tuple(6, 3, 4));
  EXPECT_EQ(toVector(tensor), toVector(testTensorReal()));
}

TEST_F(OptionsNetCDFTest, LazyReadCopy) {
  {
    Options options{{"tensor", testTensorReal()}, {"array", testArrayInt()}};
    OptionsIO::create(filename)->write(options);
  }

  Options data = OptionsIO::create(filename)->read();

  // Copy of the tree (copies the children) and of a single value
  const Options copied = data.copy();
  const Options value_copy = data["tensor"].copy();

  for (const Options* tensor : {&copied["tensor"], &value_copy}) {
    EXPECT_FALSE(tensor->is_loaded());
    EXPECT_EQ(tensor->getShape(), (std::vector<int>{6, 3, 4}));
    EXPECT_EQ(toVector(tensor->as<Tensor<BoutReal>>()), toVector(testTensorReal()));
    const auto chunk = tensor->doLazyLoad(0, 5, 0, 2, 0, 3);
    EXPECT_EQ(toVector(chunk), toVector(testTensorReal()));
  }
  EXPECT_EQ(toVector(copied["array"].as<Array<int>>()), toVector(testArrayInt()));

  // Move constructor and move assignment
  Options moved{data["tensor"].copy()};
  EXPECT_FALSE(moved.is_loaded());
  EXPECT_EQ(toVector(moved.as<Tensor<BoutReal>>()), toVector(testTensorReal()));
  Options move_assigned;
  move_assigned = std::move(moved);
  EXPECT_FALSE(move_assigned.is_loaded());
  EXPECT_EQ(toVector(move_assigned.as<Tensor<BoutReal>>()), toVector(testTensorReal()));
}

TEST_F(OptionsNetCDFTest, LazyReadCopyAssign) {
  {
    Options options{{"tensor", testTensorReal()}, {"array", testArrayInt()}};
    OptionsIO::create(filename)->write(options);
  }

  Options data = OptionsIO::create(filename)->read();

  // Copy assignment, as in out["x"] = grid["x"]. It is deprecated, but still used
  Options tensor_assigned;
  Options array_assigned;
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
  tensor_assigned = data["tensor"];
  array_assigned = data["array"];
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

  EXPECT_FALSE(tensor_assigned.is_loaded());
  EXPECT_EQ(tensor_assigned.getShape(), (std::vector<int>{6, 3, 4}));
  EXPECT_EQ(toVector(tensor_assigned.as<Tensor<BoutReal>>()), toVector(testTensorReal()));
  EXPECT_EQ(toVector(tensor_assigned.doLazyLoad(0, 5, 0, 2, 0, 3)),
            toVector(testTensorReal()));
  EXPECT_FALSE(array_assigned.is_loaded());
  EXPECT_EQ(array_assigned.getShape(), std::vector<int>{6});
  EXPECT_EQ(toVector(array_assigned.as<Array<int>>()), toVector(testArrayInt()));
  EXPECT_EQ(array_assigned.getRange<int>(1, 3), (std::vector<int>{1, 4, 1}));
}

TEST_F(OptionsNetCDFTest, LazyReadAssignValue) {
  {
    Options options{{"tensor", testTensorReal()}, {"array", testArrayInt()}};
    OptionsIO::create(filename)->write(options);
  }

  Options data = OptionsIO::create(filename)->read();

  // Assigning a value replaces the data in the file
  data["tensor"].force(Tensor<BoutReal>(1, 1, 1));
  data["array"].force(Array<int>::fromValues({7}));
  EXPECT_TRUE(data["tensor"].is_loaded());
  EXPECT_TRUE(data["array"].is_loaded());
  EXPECT_EQ(data["tensor"].as<Tensor<BoutReal>>().shape(), std::make_tuple(1, 1, 1));
  EXPECT_EQ(toVector(data["array"].as<Array<int>>()), std::vector<int>{7});
}

TEST_F(OptionsNetCDFTest, WriteLazyRead) {
  {
    Options options{{"tensor", testTensorReal()},
                    {"tensor_int", testTensorInt()},
                    {"array", testArrayInt()},
                    {"array_real", testArrayReal()}};
    OptionsIO::create(filename)->write(options);
  }

  // Write a lazily read tree to another file
  bout::testing::TempFile filename2;
  {
    Options data = OptionsIO::create(filename)->read();
    OptionsIO::create(filename2)->write(data);
  }

  Options data = OptionsIO::create(filename2)->read(false);

  EXPECT_EQ(toVector(data["tensor"].as<Tensor<BoutReal>>()), toVector(testTensorReal()));
  EXPECT_EQ(toVector(data["tensor_int"].as<Tensor<int>>()), toVector(testTensorInt()));
  EXPECT_EQ(toVector(data["array"].as<Array<int>>()), toVector(testArrayInt()));
  EXPECT_EQ(toVector(data["array_real"].as<Array<BoutReal>>()),
            toVector(testArrayReal()));
}

TEST_F(OptionsNetCDFTest, GridFileRange) {
  {
    Options options{{"array", testArrayInt()}, {"array_real", testArrayReal()}};
    OptionsIO::create(filename)->write(options);
  }

  FakeMesh localmesh{3, 3, 3};
  localmesh.setGridDataSource(new GridFile{filename});

  EXPECT_EQ(localmesh.sourceVarShape("array"), std::vector<int>{6});
  EXPECT_EQ(localmesh.sourceVarShape("array_real"), std::vector<int>{6});
  EXPECT_TRUE(localmesh.sourceVarShape("missing").empty());

  std::vector<int> ints;
  EXPECT_EQ(localmesh.get(ints, "array", 2, 3), 0);
  EXPECT_EQ(ints, (std::vector<int>{1, 5}));

  // The output vector is resized
  std::vector<BoutReal> reals;
  EXPECT_EQ(localmesh.get(reals, "array_real", 2, 1), 0);
  EXPECT_EQ(reals, (std::vector<BoutReal>{-1.0, 7.25}));

  EXPECT_NE(localmesh.get(ints, "missing", 1, 0), 0);
  EXPECT_THROW(localmesh.get(ints, "array", 3, 4), BoutException);
  EXPECT_THROW(localmesh.get(ints, "array", 2, std::numeric_limits<int>::max()),
               BoutException);

  // The BoutReal version, as the int version, is not read outside the array. It
  // returns non-zero, as if not found, rather than throwing
  EXPECT_NE(localmesh.get(reals, "array_real", 7, 0), 0);
  EXPECT_NE(localmesh.get(reals, "array_real", 2, std::numeric_limits<int>::max()), 0);
  EXPECT_EQ(localmesh.get(reals, "array_real", 6, 0), 0);
  EXPECT_EQ(reals.size(), 6);
}

#endif // BOUT_HAS_NETCDF
