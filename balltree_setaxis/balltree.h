#ifndef BALLTREE_FIXED_H
#define BALLTREE_FIXED_H

/**
 * @file balltree.h
 * @brief Implementation of Ball Tree data structure for batch processing
 * 
 * This implementation creates complete binary trees for batches of points.
 * Each leaf node contains either one point (duplicated) or two points.
 * The tree is built recursively by selecting split dimensions based on
 * maximum spread of points along each dimension.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>

using DataType = double;
using IndexType = long;
using MaskType = bool;

// ============================================================================
// Global PCA Alignment Functions
// ============================================================================

/**
 * @brief Compute centroid of a batch of points
 * 
 * @param data          Pointer to data array (num_points × num_features)
 * @param num_points    Number of points
 * @param num_features  Number of features per point
 * @param centroid      Output array for centroid (size num_features)
 */
void compute_batch_centroid(
    const DataType* data,
    IndexType num_points,
    IndexType num_features,
    DataType* centroid
) {
    // Initialize centroid to zero
    for (IndexType d = 0; d < num_features; ++d) {
        centroid[d] = 0.0;
    }
    
    // Sum all points
    for (IndexType i = 0; i < num_points; ++i) {
        for (IndexType d = 0; d < num_features; ++d) {
            centroid[d] += data[i * num_features + d];
        }
    }
    
    // Divide by number of points
    for (IndexType d = 0; d < num_features; ++d) {
        centroid[d] /= num_points;
    }
}

/**
 * @brief Compute covariance matrix for a batch of points
 * 
 * @param data          Pointer to data array (num_points × num_features)
 * @param num_points    Number of points
 * @param num_features  Number of features per point
 * @param centroid      Centroid of the points (size num_features)
 * @param cov           Output covariance matrix (size num_features × num_features, row-major)
 */
void compute_batch_covariance(
    const DataType* data,
    IndexType num_points,
    IndexType num_features,
    const DataType* centroid,
    DataType* cov
) {
    // Initialize covariance to zero
    for (IndexType i = 0; i < num_features * num_features; ++i) {
        cov[i] = 0.0;
    }
    
    // Compute covariance: sum of (x - mean)(x - mean)^T
    for (IndexType i = 0; i < num_points; ++i) {
        for (IndexType d1 = 0; d1 < num_features; ++d1) {
            DataType diff1 = data[i * num_features + d1] - centroid[d1];
            for (IndexType d2 = 0; d2 < num_features; ++d2) {
                DataType diff2 = data[i * num_features + d2] - centroid[d2];
                cov[d1 * num_features + d2] += diff1 * diff2;
            }
        }
    }
}

/**
 * @brief Find principal eigenvector of 2x2 symmetric matrix (closed-form)
 * 
 * Uses coordinate-free tie-breaking for degenerate cases by selecting
 * the direction to the furthest point from centroid.
 * 
 * @param data          Pointer to data array (num_points × num_features)
 * @param num_points    Number of points
 * @param num_features  Number of features (must be 2)
 * @param centroid     Centroid of the points (size 2)
 * @param cov           2x2 covariance matrix (row-major)
 * @param eigenvec      Output eigenvector (size 2)
 * @return              true if valid direction found, false if degenerate
 */
bool principal_eigenvector_2d(
    const DataType* data,
    IndexType num_points,
    IndexType num_features,
    const DataType* centroid,
    const DataType* cov,
    DataType* eigenvec
) {
    DataType a = cov[0], b = cov[1], c = cov[3];
    DataType trace = a + c;
    DataType discriminant_sq = (a - c) * (a - c) / 4.0 + b * b;
    DataType discriminant = std::sqrt(discriminant_sq);
    
    // Check if eigenvalues are degenerate (equal)
    DataType eigenvalue_diff = 2.0 * discriminant;
    DataType eigenvalue_scale = std::abs(trace) / 2.0 + 1e-10;
    
    if (eigenvalue_diff < 1e-7 * eigenvalue_scale) {
        // DEGENERATE CASE: Use the furthest point as the axis (coordinate-free)
        DataType max_dist_sq = -1.0;
        for (IndexType i = 0; i < num_points; ++i) {
            DataType dx = data[i * num_features + 0] - centroid[0];
            DataType dy = data[i * num_features + 1] - centroid[1];
            DataType d2 = dx * dx + dy * dy;
            if (d2 > max_dist_sq) {
                max_dist_sq = d2;
                eigenvec[0] = dx;
                eigenvec[1] = dy;
            }
        }
        DataType norm = std::sqrt(eigenvec[0] * eigenvec[0] + eigenvec[1] * eigenvec[1]);
        if (norm > 1e-12) {
            eigenvec[0] /= norm;
            eigenvec[1] /= norm;
        } else {
            // All points at centroid - use default
            eigenvec[0] = 1.0;
            eigenvec[1] = 0.0;
            return false;
        }
        return true;
    }
    
    DataType lambda1 = trace / 2.0 + discriminant;

    if (std::abs(b) > 1e-12) {
        eigenvec[0] = b;
        eigenvec[1] = lambda1 - a;
    } else {
        // When b is zero, we still need coordinate-free tie-breaking
        if (std::abs(a - c) < 1e-10) {
            // Equal eigenvalues - use furthest point
            DataType max_dist_sq = -1.0;
            for (IndexType i = 0; i < num_points; ++i) {
                DataType dx = data[i * num_features + 0] - centroid[0];
                DataType dy = data[i * num_features + 1] - centroid[1];
                DataType d2 = dx * dx + dy * dy;
                if (d2 > max_dist_sq) {
                    max_dist_sq = d2;
                    eigenvec[0] = dx;
                    eigenvec[1] = dy;
                }
            }
            DataType norm = std::sqrt(eigenvec[0] * eigenvec[0] + eigenvec[1] * eigenvec[1]);
            if (norm > 1e-12) {
                eigenvec[0] /= norm;
                eigenvec[1] /= norm;
            } else {
                eigenvec[0] = 1.0;
                eigenvec[1] = 0.0;
                return false;
            }
        } else if (a >= c) {
            eigenvec[0] = 1.0;
            eigenvec[1] = 0.0;
        } else {
            eigenvec[0] = 0.0;
            eigenvec[1] = 1.0;
        }
    }

    // Normalize
    DataType norm = std::sqrt(eigenvec[0] * eigenvec[0] + eigenvec[1] * eigenvec[1]);
    if (norm > 1e-12) {
        eigenvec[0] /= norm;
        eigenvec[1] /= norm;
    }
    return true;
}

/**
 * @brief Eigen-decomposition of a symmetric 3x3 matrix (cyclic Jacobi, to machine precision)
 *
 * Replaces the power iteration for the alignment frame: the power iteration stopped at a
 * squared step of 1e-10 (frame accurate to ~1e-5) and its start vector (the largest-norm column)
 * only follows signed-permutation rotations, so under a general rotation the frame differed by
 * ~1e-5 and near-tied median splits flipped. Jacobi converges to machine precision for any
 * rotation of the input.
 *
 * @param cov      3x3 symmetric matrix (row-major)
 * @param evals    Output eigenvalues, sorted descending (size 3)
 * @param evecs    Output eigenvectors, evecs[k] belongs to evals[k] (unit length)
 */
void symmetric_eigen_3x3(
    const DataType* cov,
    DataType* evals,
    DataType evecs[3][3]
) {
    DataType a[3][3];
    DataType v[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            a[i][j] = 0.5 * (cov[i * 3 + j] + cov[j * 3 + i]);

    const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sweep = 0; sweep < 50; ++sweep) {
        DataType off = std::abs(a[0][1]) + std::abs(a[0][2]) + std::abs(a[1][2]);
        DataType diag = std::abs(a[0][0]) + std::abs(a[1][1]) + std::abs(a[2][2]);
        if (off <= 1e-300 || off <= 1e-18 * diag) break;
        for (int k = 0; k < 3; ++k) {
            const int p = pairs[k][0], q = pairs[k][1];
            if (std::abs(a[p][q]) <= 1e-300) continue;
            // Rotation that zeroes a[p][q] (Numerical Recipes' stable form)
            const DataType theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            const DataType t = (theta >= 0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
            const DataType c = 1.0 / std::sqrt(t * t + 1.0);
            const DataType sn = t * c;
            const DataType apq = a[p][q];
            a[p][p] -= t * apq;
            a[q][q] += t * apq;
            a[p][q] = a[q][p] = 0.0;
            const int r = 3 - p - q;  // the remaining index
            const DataType arp = a[r][p], arq = a[r][q];
            a[r][p] = a[p][r] = c * arp - sn * arq;
            a[r][q] = a[q][r] = sn * arp + c * arq;
            for (int i = 0; i < 3; ++i) {
                const DataType vip = v[i][p], viq = v[i][q];
                v[i][p] = c * vip - sn * viq;
                v[i][q] = sn * vip + c * viq;
            }
        }
    }
    int order[3] = {0, 1, 2};
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2 - i; ++j)
            if (a[order[j]][order[j]] < a[order[j + 1]][order[j + 1]]) {
                const int tmp = order[j]; order[j] = order[j + 1]; order[j + 1] = tmp;
            }
    for (int k = 0; k < 3; ++k) {
        evals[k] = a[order[k]][order[k]];
        DataType norm = 0.0;
        for (int i = 0; i < 3; ++i) norm += v[i][order[k]] * v[i][order[k]];
        norm = std::sqrt(norm);
        for (int i = 0; i < 3; ++i) evecs[k][i] = v[i][order[k]] / norm;
    }
}

/**
 * @brief Unit vector from the centroid to the point furthest from the given axis (perpendicular to it)
 *
 * Coordinate-free fallback for an axis whose eigenvalue is (nearly) degenerate. With axis = 0
 * it is the direction to the furthest point. Returns false if all points lie on the axis.
 */
bool furthest_point_direction(
    const DataType* data,
    IndexType num_points,
    const DataType* centroid,
    const DataType* axis,  // unit vector, or nullptr
    DataType* direction
) {
    DataType max_d2 = -1.0;
    for (IndexType i = 0; i < num_points; ++i) {
        DataType p[3];
        for (int d = 0; d < 3; ++d) p[d] = data[i * 3 + d] - centroid[d];
        if (axis != nullptr) {
            const DataType proj = p[0] * axis[0] + p[1] * axis[1] + p[2] * axis[2];
            for (int d = 0; d < 3; ++d) p[d] -= proj * axis[d];
        }
        const DataType d2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        if (d2 > max_d2) {
            max_d2 = d2;
            for (int d = 0; d < 3; ++d) direction[d] = p[d];
        }
    }
    const DataType norm = std::sqrt(std::max(max_d2, 0.0));
    if (norm < 1e-12) return false;
    for (int d = 0; d < 3; ++d) direction[d] /= norm;
    return true;
}

// Eigenvalue gap (relative to the largest eigenvalue) below which an eigenvector is not trusted
// as an axis and furthest_point_direction is used instead.
const DataType EIGEN_GAP_TOLERANCE = 1e-9;
// Relative size of the odd moment below which it is treated as zero (scale-free).
const DataType MOMENT_TOLERANCE = 1e-12;

/**
 * @brief Apply sign disambiguation using higher-order moments
 * 
 * Ensures consistent sign of the principal direction across rotations.
 * Uses third moment (skewness) as primary signal, with fallback to
 * fifth moment for symmetric distributions. This is order-invariant
 * and works for all point arrangements.
 * 
 * @param data          Pointer to data array
 * @param num_points    Number of points
 * @param num_features  Number of features per point
 * @param centroid      Centroid of the points
 * @param direction     Principal direction (will be flipped if needed)
 */
void disambiguate_sign(
    const DataType* data,
    IndexType num_points,
    IndexType num_features,
    const DataType* centroid,
    DataType* direction
) {
    DataType skewness = 0.0, abs_third = 0.0;
    DataType fifth_moment = 0.0, abs_fifth = 0.0;

    for (IndexType i = 0; i < num_points; ++i) {
        DataType proj = 0.0;
        for (IndexType d = 0; d < num_features; ++d) {
            proj += (data[i * num_features + d] - centroid[d]) * direction[d];
        }
        DataType p3 = proj * proj * proj;
        DataType p5 = p3 * proj * proj;
        skewness += p3;
        abs_third += std::abs(p3);
        fifth_moment += p5;
        abs_fifth += std::abs(p5);
    }

    // Relative thresholds (scale-free): an odd moment counts only if it is larger than the
    // rounding of its sum. If the third moment vanishes use the fifth; if both vanish the shape is
    // symmetric along this direction and the sign is kept.
    DataType decision_signal = 0.0;
    if (std::abs(skewness) > MOMENT_TOLERANCE * abs_third) {
        decision_signal = skewness;
    } else if (std::abs(fifth_moment) > MOMENT_TOLERANCE * abs_fifth) {
        decision_signal = fifth_moment;
    }
    
    if (decision_signal < 0) {
        for (IndexType d = 0; d < num_features; ++d) {
            direction[d] = -direction[d];
        }
    }
}

/**
 * @brief Compute the alignment rotation matrix for a batch of points
 * 
 * Computes a rotation matrix that aligns the principal axis with the x-axis.
 * This makes the tree construction rotation-invariant.
 * 
 * @param data              Pointer to data array (num_points × num_features)
 * @param num_points        Number of points
 * @param num_features      Number of features per point (2 or 3)
 * @param rotation_matrix   Output rotation matrix (num_features × num_features, row-major)
 */
void compute_alignment_rotation(
    const DataType* data,
    IndexType num_points,
    IndexType num_features,
    DataType* rotation_matrix
) {
    // Initialize rotation matrix to identity
    for (IndexType i = 0; i < num_features * num_features; ++i) {
        rotation_matrix[i] = 0.0;
    }
    for (IndexType i = 0; i < num_features; ++i) {
        rotation_matrix[i * num_features + i] = 1.0;
    }
    
    if (num_points <= 1) {
        return;  // Keep identity for trivial case
    }
    
    // Compute centroid
    DataType centroid[3] = {0.0, 0.0, 0.0};
    compute_batch_centroid(data, num_points, num_features, centroid);
    
    // Compute covariance matrix
    DataType cov[9] = {0.0};  // Max 3x3
    compute_batch_covariance(data, num_points, num_features, centroid, cov);
    
    if (num_features == 3) {
        // 3D: the frame from an exact eigen-decomposition of the covariance. e1 = largest
        // eigenvector, e2 = second (each falling back to the furthest point when its eigenvalue is
        // degenerate), signs from the odd moments, e3 = e1 x e2.
        DataType evals[3], evecs[3][3];
        symmetric_eigen_3x3(cov, evals, evecs);
        if (!(evals[0] > 1e-300)) return;  // all points coincide: keep identity

        DataType e1[3], e2[3];
        const bool e1_is_eigen = (evals[0] - evals[1]) > EIGEN_GAP_TOLERANCE * evals[0];
        if (e1_is_eigen) {
            for (int d = 0; d < 3; ++d) e1[d] = evecs[0][d];
        } else if (!furthest_point_direction(data, num_points, centroid, nullptr, e1)) {
            return;
        }
        disambiguate_sign(data, num_points, num_features, centroid, e1);

        const bool e2_is_eigen = e1_is_eigen && (evals[1] - evals[2]) > EIGEN_GAP_TOLERANCE * evals[0];
        bool e2_valid = true;
        if (e2_is_eigen) {
            for (int d = 0; d < 3; ++d) e2[d] = evecs[1][d];
        } else {
            e2_valid = furthest_point_direction(data, num_points, centroid, e1, e2);
        }
        if (!e2_valid) {  // perfectly collinear points: any perpendicular axis
            e2[0] = -e1[1]; e2[1] = e1[0]; e2[2] = 0;
            if (std::abs(e1[2]) > 0.9) { e2[0] = 1; e2[1] = 0; e2[2] = 0; }
            const DataType p = e2[0] * e1[0] + e2[1] * e1[1] + e2[2] * e1[2];
            for (int d = 0; d < 3; ++d) e2[d] -= p * e1[d];
            const DataType n = std::sqrt(e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]);
            for (int d = 0; d < 3; ++d) e2[d] /= n;
        }
        disambiguate_sign(data, num_points, num_features, centroid, e2);

        const DataType e3[3] = {
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0]
        };
        for (int d = 0; d < 3; ++d) {
            rotation_matrix[0 * 3 + d] = e1[d];
            rotation_matrix[1 * 3 + d] = e2[d];
            rotation_matrix[2 * 3 + d] = e3[d];
        }
        return;
    }

    // 2D: principal direction in closed form
    DataType direction[3] = {1.0, 0.0, 0.0};
    bool valid = principal_eigenvector_2d(data, num_points, num_features, centroid, cov, direction);
    
    if (!valid) {
        // Degenerate case - use identity rotation
        return;
    }
    
    // Apply sign disambiguation
    disambiguate_sign(data, num_points, num_features, centroid, direction);
    
    // 2D: R rotates direction to [1, 0], R = [[d_x, d_y], [-d_y, d_x]]
    DataType dx = direction[0];
    DataType dy = direction[1];
    rotation_matrix[0] = dx;   rotation_matrix[1] = dy;
    rotation_matrix[2] = -dy;  rotation_matrix[3] = dx;
}

/**
 * @brief Apply alignment rotation to transform data points
 * 
 * Transforms points: aligned[i] = R @ data[i]
 * 
 * @param data              Input data array (num_points × num_features)
 * @param num_points        Number of points
 * @param num_features      Number of features per point
 * @param rotation_matrix   Rotation matrix (num_features × num_features, row-major)
 * @param aligned_data      Output aligned data array (num_points × num_features)
 */
void apply_alignment(
    const DataType* data,
    IndexType num_points,
    IndexType num_features,
    const DataType* rotation_matrix,
    DataType* aligned_data
) {
    for (IndexType i = 0; i < num_points; ++i) {
        for (IndexType d = 0; d < num_features; ++d) {
            aligned_data[i * num_features + d] = 0.0;
            for (IndexType k = 0; k < num_features; ++k) {
                aligned_data[i * num_features + d] += 
                    rotation_matrix[d * num_features + k] * data[i * num_features + k];
            }
        }
    }
}

// ============================================================================
// Original Axis-Aligned Tree Functions
// ============================================================================

/**
 * @brief Find the dimension with maximum spread for splitting points
 * 
 * @param data          Pointer to the data array (num_points × num_features)
 * @param idx_array     Array of indices into data
 * @param start         Start index in idx_array
 * @param end           End index in idx_array (exclusive)
 * @param num_features  Number of features per point
 * @return              Index of the dimension with maximum spread
 */
IndexType find_split_dimension(
    const DataType* data,
    const IndexType* idx_array,
    IndexType start,
    IndexType end,
    IndexType num_features
) {
    const IndexType num_points = end - start;
    if (num_points <= 1) return 0;  // Handle edge case

    IndexType best_dim = 0;
    DataType max_spread = 0;
    
    // Find dimension with maximum spread
    for (IndexType dim = 0; dim < num_features; ++dim) {
        // Initialize with first point's value
        DataType min_val = data[idx_array[start] * num_features + dim];
        DataType max_val = min_val;
        
        // Find min and max values along this dimension
        for (IndexType i = start + 1; i < end; ++i) {
            DataType val = data[idx_array[i] * num_features + dim];
            min_val = std::min(min_val, val);
            max_val = std::max(max_val, val);
        }
        
        const DataType spread = max_val - min_val;
        if (spread > max_spread) {
            max_spread = spread;
            best_dim = dim;
        }
    }
    
    return best_dim;
}

/**
 * @brief Partition points around median value along given dimension
 * 
 * Uses std::nth_element to efficiently partition points such that
 * the point at split_index is in its sorted position, with smaller
 * values to the left and larger values to the right.
 * 
 * @param data          Pointer to data array
 * @param node_indices  Array of indices to partition
 * @param split_dim     Dimension along which to split
 * @param split_index   Position of the split
 * @param num_features  Number of features per point
 * @param num_points    Number of points to partition
 */
void partition_node_indices(
    const DataType* data,
    IndexType* node_indices,
    IndexType split_dim,
    IndexType split_index,
    IndexType num_features,
    IndexType num_points
) {
    // Lambda for comparing points along split dimension
    auto compare = [data, split_dim, num_features](IndexType a, IndexType b) {
        return data[a * num_features + split_dim] < data[b * num_features + split_dim];
    };
    
    std::nth_element(
        node_indices,
        node_indices + split_index,
        node_indices + num_points,
        compare
    );
}

/**
 * @brief Recursively build a ball tree
 * 
 * Creates a complete binary tree by recursively splitting points
 * along dimensions with maximum spread. Leaf nodes contain either
 * one point (duplicated) or two points.
 * 
 * @param data           Pointer to data array
 * @param idx_array      Working array of indices
 * @param output_indices Output array for tree structure
 * @param output_mask    Output array indicating dummy duplicates
 * @param idx_start      Start index in idx_array
 * @param idx_end        End index in idx_array (exclusive)
 * @param output_start   Start index in output_indices
 * @param num_features   Number of features per point
 * @param current_level  Current depth in tree
 * @param max_level      Maximum tree depth
 */
void build_tree(
    const DataType* data,
    IndexType* idx_array,
    IndexType* output_indices,
    MaskType* output_mask,
    IndexType idx_start,
    IndexType idx_end,
    IndexType output_start,
    IndexType num_features,
    IndexType current_level,
    IndexType max_level
) {
    const IndexType num_points = idx_end - idx_start;
    
    // Handle leaf nodes
    if (current_level == max_level) {
        if (num_points == 1) {
            // Single point - duplicate it
            const IndexType idx = idx_array[idx_start];
            output_indices[output_start] = idx;
            output_indices[output_start + 1] = idx;
            output_mask[output_start] = true;      // Original point
            output_mask[output_start + 1] = false; // Duplicate
        } else {
            // Two or more points - take first two
            output_indices[output_start] = idx_array[idx_start];
            output_indices[output_start + 1] = idx_array[idx_start + 1];
            output_mask[output_start] = true;     // Both points are original
            output_mask[output_start + 1] = true;
        }
        return;
    }
    
    // Find best splitting dimension and partition points
    const IndexType split_dim = find_split_dimension(
        data, idx_array, idx_start, idx_end, num_features
    );
    const IndexType mid_point = (idx_start + idx_end) / 2;
    
    if (num_points > 1) {
        partition_node_indices(
            data,
            idx_array + idx_start,
            split_dim,
            mid_point - idx_start,
            num_features,
            num_points
        );
    }
    
    // Calculate output position for left child's points
    const IndexType left_size = (1 << (max_level - current_level - 1)) * 2;
    
    // Recursively build left and right subtrees
    build_tree(
        data, idx_array, output_indices, output_mask,
        idx_start, mid_point, output_start,
        num_features, current_level + 1, max_level
    );
    
    build_tree(
        data, idx_array, output_indices, output_mask,
        mid_point, idx_end, output_start + left_size,
        num_features, current_level + 1, max_level
    );
}


/**
 * @brief Partitions leaves of a complete ball tree K times again assuming the leaves were subjected to an orthogonal transformation
 * 
 * Takes leaves of a complete ball tree (power of 2 size) and partitions them
 * K times, resulting in partitions of size N/2^K.
 * 
 * @param data              Pointer to data array
 * @param idx_array         Working array of indices (initialized to [0,1,2,...])
 * @param output_indices    Output array for the partitioned indices
 * @param idx_start         Start index in idx_array
 * @param idx_end           End index in idx_array (exclusive)
 * @param output_start      Start index in output_indices
 * @param num_features      Number of features per point
 * @param current_level   How many times data was partitioned
 * @param target_level    Number of partitioning steps
 */
void partition_ball_tree(
    const DataType* data,
    IndexType* idx_array,
    IndexType* output_indices,
    IndexType idx_start,
    IndexType idx_end,
    IndexType output_start,
    IndexType num_features,
    IndexType current_level,
    IndexType target_level
) {
    const IndexType num_points = idx_end - idx_start;
    
    // If we've reached the desired partitioning level or have only one point, stop recursion
    if (target_level == current_level || num_points <= 1) {
        // Copy the indices to the output
        for (IndexType i = 0; i < num_points; ++i) {
            output_indices[output_start + i] = idx_array[idx_start + i];
        }
        return;
    }
    
    // Find best splitting dimension and partition points
    const IndexType split_dim = find_split_dimension(
        data, idx_array, idx_start, idx_end, num_features
    );
    const IndexType mid_point = (idx_start + idx_end) / 2;
    
    if (num_points > 1) {
        partition_node_indices(
            data,
            idx_array + idx_start,
            split_dim,
            mid_point - idx_start,
            num_features,
            num_points
        );
    }
    
    // Calculate output position for left child's points
    const IndexType left_size = mid_point - idx_start;
    
    // Recursively build left and right subtrees
    partition_ball_tree(
        data, idx_array, output_indices,
        idx_start, mid_point, output_start,
        num_features, current_level + 1, target_level
    );
    
    partition_ball_tree(
        data, idx_array, output_indices,
        mid_point, idx_end, output_start + left_size,
        num_features, current_level + 1, target_level
    );
}


#endif // BALLTREE_FIXED_H